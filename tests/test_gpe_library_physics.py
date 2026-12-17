"""Physics-level tests for the Cartesian GPE library.

These tests complement the operator checks in test_gpe_library.py with
analytical energies, long-time integration, reservoir coupling, thermal
noise and vortex dynamics.

Several of these are regressions for defects that produced plausible-looking
but wrong output rather than an exception — a kinetic energy that silently
dropped the imaginary part of ∇ψ, integrals missing their volume element, a
chemical potential that had no effect on the dynamics, and a renormalisation
that cancelled three-body losses.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.library.common_utils import CommonUtils as cu
from src.library.gpe_library import GPELibrary as gpe
from src.library.gpe_library import GPE2DLibrary as gpe2d
from src.library.gpe_library import GPE3DLibrary as gpe3d


def assert_close(actual, expected, *, atol=1e-12, rtol=1e-12):
    """Compare double-precision tensors including shape, dtype and device."""
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


class HarmonicFixture(unittest.TestCase):
    """A cubic grid holding the 3-D isotropic harmonic oscillator ground state."""

    device = 'cpu'

    @classmethod
    def setUpClass(cls):
        cls.n = 32
        cls.L = 12.0
        cls.x_min = [-cls.L / 2] * 3
        cls.dx = [cls.L / cls.n] * 3
        cls.dp = [2 * np.pi / cls.L] * 3
        cls.d_x = float(np.prod(cls.dx))
        (cls.x1, cls.x2, cls.x3, cls.p1, cls.p2, cls.p3,
         cls.p_sq, cls.space_grid, cls.p_grid) = gpe.init_grid(
            cls.x_min, cls.dx, cls.dp, cls.n, cls.n, cls.n, cls.device)
        gx, gy, gz = cls.space_grid
        cls.V = 0.5 * (gx ** 2 + gy ** 2 + gz ** 2)
        cls.initial = torch.exp(-cls.V).to(torch.cdouble)
        cls.initial /= torch.sqrt(cls.d_x * cls.initial.abs().square().sum())

    def setUp(self):
        """Give each test its own state even if a propagator updates in place."""
        self.psi = self.initial.clone()

    def norm_of(self, psi):
        return float(self.d_x * torch.sum(torch.abs(psi) ** 2))


class TestInitGridValues(HarmonicFixture):
    def test_real_axes_start_at_x_min_and_step_by_dx(self):
        """The spatial axis runs from x_min in steps of dx.

        First point, spacing and last point are all pinned, so an axis built with
        linspace over the closed interval -- which would make the spacing
        L/(n-1) rather than L/n -- is caught.
        """
        self.assertAlmostEqual(float(self.x1[0]), self.x_min[0], places=12)
        self.assertAlmostEqual(float(self.x1[1] - self.x1[0]), self.dx[0], places=12)
        self.assertAlmostEqual(float(self.x1[-1]), self.x_min[0] + (self.n - 1) * self.dx[0],
                               places=12)

    def test_momentum_axes_match_fftfreq(self):
        """The wrapped ordering must line up with torch.fft, or the kinetic
        operator is applied to the wrong modes."""
        expected = 2 * np.pi * torch.fft.fftfreq(self.n, d=self.dx[0], dtype=torch.float64)
        for axis in (self.p1, self.p2, self.p3):
            assert_close(axis, expected)

    def test_p_sq_is_the_squared_momentum_magnitude(self):
        """p_sq is px^2 + py^2 + pz^2, and the zero mode really is zero.

        p_sq multiplies every kinetic step, so an offset at the origin would
        add a constant energy to the whole evolution.
        """
        px, py, pz = self.p_grid
        assert_close(self.p_sq, px ** 2 + py ** 2 + pz ** 2)
        self.assertEqual(float(self.p_sq[0, 0, 0]), 0.0)

    def test_all_outputs_land_on_the_requested_device(self):
        """Axes used to be built on the host regardless of `device`."""
        tensors = [self.x1, self.x2, self.x3, self.p1, self.p2, self.p3, self.p_sq]
        tensors += list(self.space_grid) + list(self.p_grid)
        for tensor in tensors:
            self.assertEqual(tensor.device.type, self.device)
            self.assertEqual(tensor.dtype, torch.float64)

    def test_meshgrids_use_ij_indexing(self):
        """'xy' indexing would transpose the first two axes against p_sq."""
        gx, gy, _ = self.space_grid
        assert_close(gx[:, 0, 0], self.x1)
        assert_close(gy[0, :, 0], self.x2)


class TestEnergyAllocation(HarmonicFixture):
    def test_nyquist_energy_and_chemical_potential(self):
        """The highest even-grid mode has kinetic energy (pi/dx)^2 / 2 on each axis.

        An alternating field has a vanishing sampled first derivative. Its
        Laplacian, which drives propagation, still gives finite energy.
        """
        shape = (8, 6, 10)
        dx = (0.5, 0.25, 1.0)
        volume = float(np.prod(dx))
        axes = [2 * np.pi * torch.fft.fftfreq(n, h, dtype=torch.float64, device=self.device)
                for n, h in zip(shape, dx)]
        trap = torch.zeros(shape, dtype=torch.float64, device=self.device)
        for axis, (n, h) in enumerate(zip(shape, dx)):
            with self.subTest(axis=axis):
                sign = 1 - 2 * (torch.arange(n, device=self.device) % 2)
                view = [1, 1, 1]
                view[axis] = n
                wave = sign.reshape(view).expand(shape).to(torch.cdouble)
                wave = wave / np.sqrt(volume * wave.numel())
                expected = 0.5 * (np.pi / h)**2
                energy = gpe.calculate_energy_allocation(wave, trap, axes, volume, u=0.0)
                mu = gpe.calculate_chemical_potential(wave, trap, 0.0, axes, volume)
                self.assertAlmostEqual(mu, expected, places=10)
                for key in ('e_kin', 'E_total'):
                    assert_close(energy[key], trap.new_tensor(expected))

    def test_mixed_fourier_modes(self):
        """Orthogonal waves contribute energies weighted by their populations.

        Combine a regular mode and a Nyquist mode in a different direction.
        The amplitudes 3 and 4 give probabilities 9/25 and 16/25.
        """
        x, y, _ = self.space_grid
        k, nyquist = 4 * np.pi / self.L, np.pi / self.dx[1]
        wave = (3 * torch.exp(1j * k * x) + 4j * torch.cos(nyquist * y)) / (5 * self.L**1.5)
        expected = (9 * k**2 + 16 * nyquist**2) / 50
        for axes in ((self.p1, self.p2, self.p3), self.p_grid):
            energy = gpe.calculate_energy_allocation(wave, self.V, axes, self.d_x, u=0.0)
            assert_close(energy['e_kin'], x.new_tensor(expected))

    def test_kinetic_energy_matches_hamiltonian(self):
        """An arbitrary complex state agrees with the Fourier Laplacian expectation."""
        generator = torch.Generator(device=self.device).manual_seed(12)
        psi = torch.randn(self.psi.shape, device=self.device, dtype=torch.cdouble, generator=generator)
        psi /= self.norm_of(psi)**0.5
        kinetic_psi = torch.fft.ifftn(0.5 * self.p_sq * torch.fft.fftn(psi))
        expected = self.d_x * (psi.conj() * kinetic_psi).sum().real
        actual = gpe.calculate_energy_allocation(psi, self.V, self.p_grid, self.d_x, u=0.0)
        assert_close(actual['e_kin'], expected)


    def test_matches_the_analytic_harmonic_oscillator(self):
        """Virial theorem: e_kin = e_pot = 0.75, E = 1.5 in units of ħω_ho."""
        energies = gpe.calculate_energy_allocation(
            self.psi, self.V, (self.p1, self.p2, self.p3), self.d_x, u=0.0)
        self.assertAlmostEqual(float(energies['e_kin'].real), 0.75, places=5)
        self.assertAlmostEqual(float(energies['e_pot'].real), 0.75, places=5)
        self.assertAlmostEqual(float(energies['E_total'].real), 1.5, places=5)

    def test_energy_is_independent_of_grid_spacing(self):
        """The volume element is what makes this true; without it E scales as 1/d_x."""
        coarse = gpe.calculate_energy_allocation(
            self.psi, self.V, (self.p1, self.p2, self.p3), self.d_x, u=0.0)

        n = 48
        dx = [self.L / n] * 3
        d_x = float(np.prod(dx))
        _, _, _, p1, p2, p3, _, (gx, gy, gz), _ = gpe.init_grid(
            self.x_min, dx, [2 * np.pi / self.L] * 3, n, n, n, self.device)
        psi = gpe.normalize(torch.exp(-(gx ** 2 + gy ** 2 + gz ** 2) / 2).to(torch.cdouble), d_x)
        fine = gpe.calculate_energy_allocation(
            psi, 0.5 * (gx ** 2 + gy ** 2 + gz ** 2), (p1, p2, p3), d_x, u=0.0)

        self.assertAlmostEqual(float(coarse['E_total'].real),
                               float(fine['E_total'].real), places=5)

    def test_kinetic_energy_includes_the_phase_gradient(self):
        """Boosting by k adds exactly k²/2; dropping Im(∇ψ) would lose it."""
        gx = self.space_grid[0]
        boosted = self.psi * torch.exp(1j * 1.0 * gx)
        rest = gpe.calculate_energy_allocation(
            self.psi, self.V, (self.p1, self.p2, self.p3), self.d_x, u=0.0)
        moving = gpe.calculate_energy_allocation(
            boosted, self.V, (self.p1, self.p2, self.p3), self.d_x, u=0.0)
        self.assertAlmostEqual(float(moving['e_kin'].real) - float(rest['e_kin'].real),
                               0.5, places=5)

    def test_accepts_both_axis_and_meshgrid_momentum_conventions(self):
        """Passing three 1-D momentum axes and passing three meshgrids agree.

        Both conventions are in use across the codebase, so the routine broadcasts
        whichever it is given; the results must be identical to machine precision.
        """
        from_axes = gpe.calculate_energy_allocation(
            self.psi, self.V, (self.p1, self.p2, self.p3), self.d_x, u=1.0)
        from_grids = gpe.calculate_energy_allocation(
            self.psi, self.V, self.p_grid, self.d_x, u=1.0)
        self.assertAlmostEqual(float(from_axes['e_kin'].real),
                               float(from_grids['e_kin'].real), places=12)

    def test_interaction_energy_scales_linearly_with_u(self):
        """The normalized Gaussian gives E_int = u / (2 (2*pi)^(3/2)).

        Its absolute value catches a missing factor of one half or a zero
        interaction term. Tripling the coupling then checks linearity.
        """
        one = gpe.calculate_energy_allocation(
            self.psi, self.V, (self.p1, self.p2, self.p3), self.d_x, u=1.0)
        three = gpe.calculate_energy_allocation(
            self.psi, self.V, (self.p1, self.p2, self.p3), self.d_x, u=3.0)
        expected = 0.5 / (2 * np.pi)**1.5
        self.assertAlmostEqual(float(one['e_int'].real), expected, places=9)
        self.assertAlmostEqual(3 * float(one['e_int'].real),
                               float(three['e_int'].real), places=12)

    def test_complex_potential_contributes_only_its_real_part(self):
        """An absorbing potential does not change the energy, which stays real.

        The CAP is an imaginary term added for numerical purposes; counting it as
        energy would make the reported total complex and meaningless.
        """
        absorbing = self.V - 2j * torch.ones_like(self.V)
        with_absorber = gpe.calculate_energy_allocation(
            self.psi, absorbing, (self.p1, self.p2, self.p3), self.d_x, u=1.0)
        without = gpe.calculate_energy_allocation(
            self.psi, self.V, (self.p1, self.p2, self.p3), self.d_x, u=1.0)
        self.assertAlmostEqual(float(with_absorber['e_pot'].real),
                               float(without['e_pot'].real), places=12)
        self.assertFalse(torch.is_complex(torch.as_tensor(with_absorber['E_total'])))

    def test_missing_interaction_strength_raises(self):
        """Omitting u raises rather than defaulting it to zero.

        Silently assuming a non-interacting gas would return a plausible number for
        an interacting run.
        """
        with self.assertRaises(ValueError):
            gpe.calculate_energy_allocation(
                self.psi, self.V, (self.p1, self.p2, self.p3), self.d_x)

    def test_total_is_the_sum_of_the_parts(self):
        """E_total equals e_kin + e_pot + e_int exactly.

        The interaction integral carries u/2 in the energy and u in the
        chemical potential. The energy sum must count e_int exactly once.
        """
        e = gpe.calculate_energy_allocation(
            self.psi, self.V, (self.p1, self.p2, self.p3), self.d_x, u=2.0)
        self.assertAlmostEqual(
            float(e['E_total'].real),
            float((e['e_kin'] + e['e_pot'] + e['e_int']).real), places=12)


class TestChemicalPotential(HarmonicFixture):
    def test_non_interacting_ground_state(self):
        """For the non-interacting ground state mu equals the energy, 3/2.

        Without interactions there is no distinction between adding a particle and
        the energy per particle, so the two agree exactly.
        """
        mu = gpe.calculate_chemical_potential(
            self.psi, self.V, 0.0, (self.p1, self.p2, self.p3), self.d_x)
        self.assertAlmostEqual(mu, 1.5, places=5)

    def test_counts_the_interaction_energy_twice(self):
        """mu exceeds E_total by exactly one interaction energy.

        mu = dE/dN and the interaction energy scales as N^2, so the interaction
        term enters mu twice and the total once. That factor is why the models
        compute mu as e_kin + e_pot + 2*e_int.
        """
        e = gpe.calculate_energy_allocation(
            self.psi, self.V, (self.p1, self.p2, self.p3), self.d_x, u=4.0)
        mu = gpe.calculate_chemical_potential(
            self.psi, self.V, 4.0, (self.p1, self.p2, self.p3), self.d_x)
        self.assertAlmostEqual(mu - float(e['E_total'].real),
                               float(e['e_int'].real), places=12)

    def test_returns_a_python_float(self):
        """mu comes back as a float, not a zero-dimensional tensor.

        The models store it in their parameters and format it into log messages, so
        a tensor would print as `tensor(1.5)` and would not compare cleanly.
        """
        mu = gpe.calculate_chemical_potential(
            self.psi, self.V, 1.0, (self.p1, self.p2, self.p3), self.d_x)
        self.assertIsInstance(mu, float)

    def test_agrees_with_the_ground_state_solvers_own_estimate(self):
        """Compare both estimates on the same state before the descent update.

        The descent reports mu for its input. A deliberately nonstationary
        state makes an accidental comparison to the updated state visible.
        """
        from src.library.ground_state import GroundState

        u = 20.0
        mu_lib = gpe.calculate_chemical_potential(
            self.psi, self.V, u, (self.p1, self.p2, self.p3), self.d_x)
        _, _, residual, mu_gs = GroundState.steepest_descent(
            self.psi.clone(), 0.05 * min(self.dx)**2, self.p_sq, self.V, self.d_x, u)
        self.assertGreater(float(residual), 1e-4)
        self.assertAlmostEqual(float(mu_gs), mu_lib, places=10)


class TestModGradPsiComplex(HarmonicFixture):
    def test_plane_wave_gradient_is_the_wavenumber(self):
        """The gradient magnitude stays constant as a complex plane wave rotates."""
        gx = self.space_grid[0]
        k = float(self.p1[2])
        psi = torch.exp(1j * k * gx).to(torch.cdouble)
        grad = gpe.mod_grad_psi(psi, (self.p1, self.p2, self.p3))
        torch.testing.assert_close(grad, torch.full_like(gx, abs(k)), atol=1e-12, rtol=0)

    def test_matches_the_analytic_gradient_of_a_real_gaussian(self):
        """|grad exp(-r^2/2)| = r exp(-r^2/2) on the interior of the box.

        Only the central cells are compared: the Gaussian is not periodic on this
        window, so the spectral derivative rings near the edges.
        """
        gx, gy, gz = self.space_grid
        psi = torch.exp(-(gx ** 2 + gy ** 2 + gz ** 2) / 2).to(torch.cdouble)
        grad = gpe.mod_grad_psi(psi, (self.p1, self.p2, self.p3))
        expected = torch.sqrt(gx ** 2 + gy ** 2 + gz ** 2) * torch.abs(psi)
        interior = (slice(8, 24), slice(8, 24), slice(8, 24))
        self.assertLess(float((grad[interior] - expected[interior]).abs().max()), 1e-4)

    def test_axes_and_meshgrids_agree(self):
        """The gradient is the same whether momentum axes or meshgrids are passed."""
        from_axes = gpe.mod_grad_psi(self.psi, (self.p1, self.p2, self.p3))
        from_grids = gpe.mod_grad_psi(self.psi, self.p_grid)
        torch.testing.assert_close(from_axes, from_grids, atol=1e-14, rtol=0)

    def test_result_is_non_negative_everywhere(self):
        """The returned quantity is a magnitude, so it is never negative.

        The state carries a phase gradient here, which is what makes the underlying
        derivative complex and the magnitude a non-trivial combination.
        """
        grad = gpe.mod_grad_psi(self.psi * torch.exp(1j * self.space_grid[0]),
                                (self.p1, self.p2, self.p3))
        self.assertGreaterEqual(float(grad.min()), 0.0)

    def test_rejects_a_four_dimensional_field(self):
        """A field with more than three dimensions is rejected."""
        with self.assertRaises(ValueError):
            gpe.mod_grad_psi(torch.ones(2, 2, 2, 2, dtype=torch.cdouble),
                             (self.p1, self.p2, self.p3, self.p1))

    def test_rejects_too_few_momentum_axes(self):
        """Fewer momentum axes than field dimensions is rejected rather than
        broadcasting the missing one.
        """
        with self.assertRaises(ValueError):
            gpe.mod_grad_psi(self.psi, (self.p1, self.p2))


class TestSplitStepNorm(HarmonicFixture):
    def test_conserves_norm_for_a_real_potential(self):
        """A unitary propagator needs no renormalisation to hold N fixed."""
        psi = self.psi.clone()
        for _ in range(500):
            psi = gpe.split_step_step(psi, self.V, 0.005, self.p_sq, self.d_x)
        self.assertAlmostEqual(self.norm_of(psi), 1.0, places=10)

    def test_uniform_absorption(self):
        """A uniform loss rate Gamma scales the entire field by exp(-Gamma*t)."""
        psi = torch.full_like(self.psi, (1 + 1j) / np.sqrt(2 * self.L**3))
        for rate in (0.2, 1.3):
            with self.subTest(rate=rate):
                potential = torch.full_like(psi, -1j * rate)
                out = gpe.split_step_step(psi.clone(), potential, 0.3, self.p_sq, self.d_x)
                assert_close(out, psi * np.exp(-rate * 0.3))
                self.assertAlmostEqual(self.norm_of(out), np.exp(-2 * rate * 0.3), places=12)

    def test_three_body_loss_removes_atoms(self):
        """For V = -i K n^2 the uniform density follows n' = -2 K n^3.

        Freezing V during each step makes this update first order globally.
        Refining time must approach the exact density at fixed final time.
        """
        for rate in (0.25, 1.0):
            with self.subTest(rate=rate):
                final_time = 0.5
                exact = 1 / np.sqrt(1 + 4 * rate * final_time)
                errors = []
                for steps in (32, 64):
                    psi = torch.ones((4, 4, 4), dtype=torch.cdouble, device=self.device)
                    p_sq = self.p_sq[:4, :4, :4]
                    for _ in range(steps):
                        loss = -1j * rate * psi.abs()**4
                        psi = gpe.split_step_step(psi, loss, final_time / steps, p_sq, 1 / 64)
                    density = psi.abs().square()
                    errors.append(float((density - exact).abs().max()))
                self.assertLess(errors[1], 0.003)
                self.assertLessEqual(errors[1], 0.55 * errors[0] + 1e-12)

    def test_renormalise_flag_forces_number_conservation(self):
        """With renormalise=True the norm is 1 even though the potential is lossy.

        This is the flag the ground-state search needs and the SGPE must not use;
        the test next to it shows what it costs when the loss is meant to be real.
        """
        utot = self.V + 1j * (-50.0 * torch.abs(self.psi) ** 4)
        out = gpe.split_step_step(self.psi, utot, 0.005, self.p_sq, self.d_x,
                                  renormalise=True)
        self.assertAlmostEqual(self.norm_of(out), 1.0, places=12)
        raw = gpe.split_step_step(self.psi, utot, 0.005, self.p_sq, self.d_x)
        assert_close(out, raw / self.norm_of(raw)**0.5)

    def test_ground_state_density_is_stationary(self):
        """The ground-state density does not drift over 200 steps.

        A stationary state only picks up a global phase, so its density is a fixed
        point; drift here means the propagator is not stepping the state it claims.
        """
        psi = self.psi.clone()
        for _ in range(200):
            psi = gpe.split_step_step(psi, self.V, 0.005, self.p_sq, self.d_x)
        drift = float((torch.abs(psi) ** 2 - torch.abs(self.psi) ** 2).abs().max())
        self.assertLess(drift, 1e-5)

    def test_harmonic_motion_and_energy_conservation(self):
        """A displaced Gaussian follows x(t) = x0 cos(t) + p0 sin(t).

        Track position, momentum, width and energy exchange over a full
        oscillation. Norm or total energy alone would accept a frozen state.
        """
        x = self.space_grid[0]
        x0, p0 = 0.45, 0.3
        psi = self.psi * torch.exp(x0 * x - x0**2 / 2 + 1j * p0 * x)
        dt = 2 * np.pi / 640
        for step in range(1, 641):
            psi = gpe.split_step_step(psi, self.V, dt, self.p_sq, self.d_x)
            if step % 80:
                continue
            with self.subTest(step=step):
                t = step * dt
                position = x0 * np.cos(t) + p0 * np.sin(t)
                momentum = p0 * np.cos(t) - x0 * np.sin(t)
                mass = psi.abs().square() * self.d_x
                mean = (x * mass).sum()
                self.assertAlmostEqual(float(mean), position, delta=3e-5)
                self.assertAlmostEqual(float(((x - mean)**2 * mass).sum()), 0.5, delta=3e-5)
                spectrum = torch.fft.fftn(psi, norm='ortho')
                px = (self.p_grid[0] * spectrum.abs().square()).sum() * self.d_x
                self.assertAlmostEqual(float(px), momentum, delta=3e-5)
                e = gpe.calculate_energy_allocation(psi, self.V, self.p_grid, self.d_x, u=0.)
                self.assertAlmostEqual(float(e['e_kin']), 0.75 + momentum**2 / 2, delta=4e-5)
                self.assertAlmostEqual(float(e['e_pot']), 0.75 + position**2 / 2, delta=4e-5)
                self.assertAlmostEqual(float(e['E_total']), 1.5 + (x0**2 + p0**2) / 2, delta=1e-5)


class TestSGPEStep(HarmonicFixture):
    def setUp(self):
        super().setUp()
        self.mu_gs = gpe.calculate_chemical_potential(
            self.psi, self.V, 0.0, (self.p1, self.p2, self.p3), self.d_x)

    def _run(self, mu, steps=400, gamma=0.05, **kwargs):
        psi = self.psi.clone()
        for _ in range(steps):
            psi = gpe.sgpe_step(psi, self.V, mu, gamma, 0.005, self.p_sq, self.d_x, **kwargs)
        return psi

    def test_exact_plane_wave_damping(self):
        """Each mode evolves by exp(-(gamma+i)(E-mu)t) in a uniform trap."""
        trap = torch.full_like(self.V, 0.375)
        for mode, gamma, dt, offset in ((0, 0.2, 0.04, 0.7), (2, 0.05, 0.02, -1.2),
                                        (-3, 0.12, 0.03, 0.0), (1, 0.0, 0.05, 1.5)):
            with self.subTest(mode=mode, gamma=gamma, dt=dt, offset=offset):
                k = 2 * np.pi * mode / self.L
                mu = 0.5 * k**2 + 0.375 + offset
                initial = torch.exp(1j * k * self.space_grid[2]) / self.L**1.5
                psi = initial.clone()
                for _ in range(8):
                    psi = gpe.sgpe_step(psi, trap, mu, gamma, dt, self.p_sq, self.d_x)
                expected = initial * np.exp((gamma + 1j) * offset * 8 * dt)
                assert_close(psi, expected)
                self.assertAlmostEqual(self.norm_of(psi), np.exp(2 * gamma * offset * 8 * dt),
                                       places=11)

    def test_reservoir_above_mu_grows_the_condensate(self):
        """A reservoir held above the state's own mu feeds atoms in.

        The norm is free to move -- the SGPE step does not renormalise -- so growth
        shows up directly as a norm above 1.
        """
        self.assertGreater(self.norm_of(self._run(self.mu_gs + 0.5)), 1.05)

    def test_reservoir_below_mu_shrinks_the_condensate(self):
        """A reservoir held below the state's own mu drains atoms out."""
        self.assertLess(self.norm_of(self._run(self.mu_gs - 0.5)), 0.95)

    def test_ground_state_is_a_fixed_point_at_its_own_mu(self):
        """At equilibrium both the norm and the complex ground state stay fixed.

        In the reservoir frame the ground-state phase is stationary. Allow
        for the finite splitting error accumulated over 400 steps.
        """
        actual = self._run(self.mu_gs)
        self.assertAlmostEqual(self.norm_of(actual), 1.0, delta=1e-3)
        torch.testing.assert_close(actual, self.psi, atol=1e-5, rtol=0)

    def test_growth_is_monotonic_in_mu(self):
        """The further the reservoir sits above the state's own mu, the more
        atoms it feeds in.

        The comparison is strict: comparing against ``sorted()`` alone would
        also accept four identical norms, which is exactly what a mu with no
        effect on the dynamics would produce.
        """
        norms = [self.norm_of(self._run(self.mu_gs + delta))
                 for delta in (-0.5, -0.2, 0.2, 0.5)]
        for lower, higher in zip(norms, norms[1:]):
            self.assertLess(lower, higher, msg=f"not increasing in mu: {norms}")

    def test_forced_norm_removes_mu_growth_but_preserves_phase(self):
        """Rescaling cancels reservoir growth while retaining the global phase."""
        low = self._run(self.mu_gs - 5.0, steps=50, renormalise=True)
        high = self._run(self.mu_gs + 5.0, steps=50, renormalise=True)
        self.assertAlmostEqual(self.norm_of(low), 1.0, places=12)
        assert_close(high, low * np.exp(1j * 10 * 50 * 0.005))

    def test_zero_damping_reduces_to_unitary_evolution(self):
        """Zero damping reproduces GPE dynamics in the reservoir phase frame.

        Boost the state so an identity map would conserve norm but fail the
        field comparison. Subtracting mu adds a global exp(i mu t) phase.
        """
        dt, steps = 0.005, 100
        initial = self.psi * torch.exp(1j * self.p1[2] * self.space_grid[0])
        actual, expected = initial.clone(), initial.clone()
        for _ in range(steps):
            actual = gpe.sgpe_step(actual, self.V, self.mu_gs, 0.0, dt, self.p_sq, self.d_x)
            expected = gpe.split_step_step(expected, self.V, dt, self.p_sq, self.d_x)
        self.assertAlmostEqual(self.norm_of(actual), 1.0, places=9)
        expected *= np.exp(1j * self.mu_gs * steps * dt)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    def test_damping_lowers_the_energy_of_an_excited_state(self):
        """Damping removes energy from a state that is not the ground state.

        The state is renormalised before the energies are compared, so the drop
        cannot be an artefact of atoms having been drained away.
        """
        gx, gy, gz = self.space_grid
        excited = gpe.normalize(self.psi * (1.0 + 0.4 * gx ** 2), self.d_x)
        before = gpe.calculate_energy_allocation(
            excited, self.V, (self.p1, self.p2, self.p3), self.d_x, u=0.0)['E_total'].real
        psi = excited
        for _ in range(400):
            psi = gpe.sgpe_step(psi, self.V, self.mu_gs, 0.1, 0.005, self.p_sq, self.d_x)
        psi = gpe.normalize(psi, self.d_x)
        after = gpe.calculate_energy_allocation(
            psi, self.V, (self.p1, self.p2, self.p3), self.d_x, u=0.0)['E_total'].real
        self.assertLess(float(after), float(before))


class TestThermalNoise(HarmonicFixture):
    """Check the statistics of each backend without requiring identical CPU and GPU draws."""

    def setUp(self):
        """Seed and restore only the generator used by the current device."""
        if self.device == 'cuda':
            self.rng = torch.cuda.default_generators[torch.cuda.current_device()]
        else:
            self.rng = torch.random.default_generator
        self.addCleanup(self.rng.set_state, self.rng.get_state())
        self.rng.manual_seed(11)

    def draw(self, shape=(16, 16, 16), **kwargs):
        """Generate one increment using common nonzero model parameters."""
        options = dict(gamma=0.07, kT=1.5, dtau=0.02, d_x=0.125, device=self.device)
        options.update(kwargs)
        return gpe.generate_thermal_noise(shape, **options)

    def test_gaussian_quadrature_statistics(self):
        """Each quadrature is centred Gaussian with variance gamma*kT*dt/dV.

        Six standard errors for the mean, variance, skewness and excess
        kurtosis allow for sampling noise while testing both components.
        """
        samples = torch.stack([self.draw() for _ in range(64)])
        self.assertEqual(samples.shape, (64, 16, 16, 16))
        self.assertEqual(samples.dtype, torch.cdouble)
        self.assertEqual(samples.device, self.V.device)
        variance = 0.07 * 1.5 * 0.02 / 0.125
        n = samples.numel()
        for values in (samples.real, samples.imag):
            scaled = values / np.sqrt(variance)
            self.assertLess(abs(float(scaled.mean())), 6 / np.sqrt(n))
            self.assertAlmostEqual(float(scaled.var()), 1, delta=6 * np.sqrt(2 / n))
            z = (scaled - scaled.mean()) / scaled.std()
            self.assertLess(abs(float(z.pow(3).mean())), 6 * np.sqrt(6 / n))
            self.assertAlmostEqual(float(z.pow(4).mean()), 3, delta=6 * np.sqrt(24 / n))
        power = float(samples.abs().square().mean())
        self.assertAlmostEqual(power / (2 * variance), 1, delta=6 / np.sqrt(n))

    def test_white_noise_correlations(self):
        """Check centred correlations across quadratures, neighbouring sites and draws."""
        samples = torch.stack([self.draw() for _ in range(32)])
        real, imag = samples.real, samples.imag

        def check_uncorrelated(a, b):
            a, b = a - a.mean(), b - b.mean()
            corr = (a * b).mean() / (a.std() * b.std())
            self.assertLess(abs(float(corr)), 6 / np.sqrt(a.numel()))

        check_uncorrelated(real, imag)
        for dim in range(4):
            with self.subTest(dimension=dim):
                for field in (real, imag):
                    # Pair even and odd samples so each observation is used once.
                    pairs = field.movedim(dim, 0)
                    check_uncorrelated(pairs[::2], pairs[1::2])

    def test_noise_parameter_scaling(self):
        """Replaying a draw isolates each square-root factor and inverse volume."""
        state = self.rng.get_state()
        reference = self.draw()
        for key, value, factor in (('gamma', 0.28, 2), ('kT', 6.0, 2),
                                   ('dtau', 0.08, 2), ('d_x', 0.5, 0.5)):
            with self.subTest(parameter=key):
                self.rng.set_state(state)
                assert_close(self.draw(**{key: value}), factor * reference)

    def test_zero_noise_limits(self):
        """No damping, temperature or elapsed time means no stochastic increment."""
        for key in ('gamma', 'kT', 'dtau'):
            with self.subTest(parameter=key):
                noise = self.draw(**{key: 0.0})
                self.assertEqual(int(torch.count_nonzero(noise)), 0)

    def test_projection_removes_modes_above_the_cutoff(self):
        """A populated shell exactly at the cutoff survives with its original phase."""
        kinetic = self.p_sq * 0.5
        cutoff = float(kinetic[2, 1, 0])
        state = self.rng.get_state()
        plain = self.draw(self.p_sq.shape)
        self.rng.set_state(state)
        projected = self.draw(self.p_sq.shape, p_sq=self.p_sq, e_cut=cutoff)
        expected = torch.fft.fftn(plain, norm='forward')
        for mask in (kinetic < cutoff, kinetic == cutoff, kinetic > cutoff):
            self.assertGreater(int(torch.count_nonzero(expected[mask])), 0)
        expected[kinetic > cutoff] = 0
        assert_close(torch.fft.fftn(projected, norm='forward'), expected, rtol=0)

    def test_projection_requires_both_parameters(self):
        """The momentum grid and cutoff must both be present to filter a draw."""
        state = self.rng.get_state()
        plain = self.draw(self.p_sq.shape)
        for options in (dict(p_sq=self.p_sq), dict(e_cut=1.0)):
            self.rng.set_state(state)
            assert_close(self.draw(self.p_sq.shape, **options), plain, atol=0, rtol=0)


class TestCrossSectionLine(unittest.TestCase):
    """The snapshot buffer is allocated as (shots, n1), so axis=1 must be n1 long."""

    def setUp(self):
        self.n1, self.n2, self.n3 = 8, 4, 6
        self.psi = torch.randn(self.n1, self.n2, self.n3, dtype=torch.cdouble,
                               generator=torch.Generator().manual_seed(0))

    def test_axis_one_returns_a_profile_along_x(self):
        """axis=1 integrates out y at the z midplane, giving an n1-long profile."""
        line = gpe2d.calculate_cross_section_line(self.psi, axis=1)
        self.assertEqual(line.shape, (self.n1,))
        expected = torch.sum(torch.abs(self.psi[:, :, self.n3 // 2]) ** 2, dim=1)
        assert_close(line, expected)

    def test_axis_two_returns_a_profile_along_z(self):
        """axis=2 integrates out y at the x midplane, giving an n3-long profile."""
        line = gpe2d.calculate_cross_section_line(self.psi, axis=2)
        self.assertEqual(line.shape, (self.n3,))
        expected = torch.sum(torch.abs(self.psi[self.n1 // 2, :, :]) ** 2, dim=0)
        assert_close(line, expected)

    def test_default_axis_is_x(self):
        """Calling without an axis is the same as asking for axis=1."""
        self.assertTrue(torch.equal(gpe2d.calculate_cross_section_line(self.psi),
                                    gpe2d.calculate_cross_section_line(self.psi, axis=1)))

    def test_fits_the_snapshot_buffer_on_a_non_cubic_grid(self):
        """With n1 != n3 the old orientation raised a shape mismatch here."""
        buffer = self.psi.real.new_zeros(3, self.n1)
        buffer[0, :] = gpe2d.calculate_cross_section_line(self.psi, axis=1)
        self.assertTrue(torch.all(torch.isfinite(buffer[0])))

    def test_values_are_non_negative_densities(self):
        """The profile is a sum of squared magnitudes, so it is never negative."""
        self.assertGreaterEqual(float(gpe2d.calculate_cross_section_line(self.psi).min()), 0.0)

    def test_invalid_axis_raises(self):
        """Only axes 1 and 2 are defined; 3 is rejected."""
        with self.assertRaises(ValueError):
            gpe2d.calculate_cross_section_line(self.psi, axis=3)


class TestCreateVorticesVectorised(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n1, cls.n2, cls.n3 = 32, 6, 24
        cls.x1, cls.x2, cls.x3, *_ = gpe.init_grid(
            [-6.0, -3.0, -5.0],
            [12 / cls.n1, 6 / cls.n2, 10 / cls.n3],
            [2 * np.pi / 12, 2 * np.pi / 6, 2 * np.pi / 10],
            cls.n1, cls.n2, cls.n3, 'cpu')

    def _create(self, vortices):
        return gpe2d.create_vortices(vortices, self.x1, self.x2, self.x3,
                                     self.n1, self.n2, self.n3, 'cpu')

    def test_matches_polar_angle_away_from_cores(self):
        """The unit phase factor equals the product of signed polar windings.

        atan2(z, x) is independent of the implementation's half-angle formula.
        Compare modulo 2*pi and exclude cores where direction is undefined.
        """
        vortices = np.array([[0, 7, -5], [0, -6, 3], [1, -2, 3]])
        expected = torch.ones((self.n1, self.n3), dtype=torch.cdouble)
        valid = torch.ones_like(expected, dtype=torch.bool)
        for dx, dz, charge in vortices.T:
            x = self.x1[:, None] - self.x1[self.n1 // 2 + dx]
            z = self.x3[None, :] - self.x3[self.n3 // 2 + dz]
            valid &= (x != 0) | (z != 0)
            expected *= torch.exp(1j * int(charge) * torch.atan2(z, x))
        actual = torch.exp(1j * self._create(vortices)[:, 0, :])
        assert_close(actual[valid], expected[valid], rtol=0)

    def test_single_vortex_winds_by_two_pi_per_unit_charge(self):
        """The phase accumulates 2*pi*q around a loop enclosing one core.

        The circle is sampled in 24 steps so no single step approaches pi, which
        would make the unwrapping ambiguous for |q| >= 2. Charges +1, +2 and -1 are
        checked, so both the magnitude and the sign of the winding are pinned.
        """
        for charge in (1, 2, -1):
            phase = self._create(np.array([[0], [0], [charge]]))
            # Sample a full circle finely enough that no single step reaches pi,
            # otherwise the unwrapping is ambiguous for |charge| >= 2.
            radius, samples = 6, 24
            ring = []
            for s in range(samples):
                angle = 2 * np.pi * s / samples
                k = int(round(radius * np.cos(angle)))
                i = int(round(radius * np.sin(angle)))
                ring.append(float(phase[self.n1 // 2 + k, 0, self.n3 // 2 + i]))
            ring.append(ring[0])
            steps = [ring[j + 1] - ring[j] for j in range(samples)]
            steps = [(s + np.pi) % (2 * np.pi) - np.pi for s in steps]
            self.assertAlmostEqual(sum(steps), 2 * np.pi * charge, places=6)

    def test_phase_is_real_valued(self):
        """The routine returns a real float64 phase, not a complex factor.

        Callers multiply psi by exp(i*phase), so a complex return would square the
        imprint.
        """
        phase = self._create(np.array([[0], [0], [1]]))
        self.assertFalse(torch.is_complex(phase))
        self.assertEqual(phase.dtype, torch.float64)

    def test_phase_is_uniform_along_y(self):
        """The imprint is a straight vortex line: every y slice is identical.

        The vortex is placed off-centre so the slices are non-trivial rather than
        uniform in x and z as well.
        """
        phase = self._create(np.array([[3], [2], [1]]))
        for j in range(1, self.n2):
            self.assertTrue(torch.equal(phase[:, j, :], phase[:, 0, :]))

    def test_result_is_finite_everywhere_including_the_core(self):
        """The phase is finite even at the core, where the angle is undefined.

        A NaN there would spread across the whole array on the next FFT.
        """
        phase = self._create(np.array([[0], [0], [1]]))
        self.assertTrue(bool(torch.all(torch.isfinite(phase))))

    def test_opposite_charges_have_zero_net_winding(self):
        """A vortex-antivortex pair is topologically neutral: any loop enclosing
        both accumulates no net phase (the field itself only decays with
        distance, it does not vanish at finite range)."""
        pair = self._create(np.array([[4, -4], [0, 0], [1, -1]]))
        radius, samples = 10, 32
        ring = []
        for s in range(samples):
            angle = 2 * np.pi * s / samples
            k = int(round(radius * np.cos(angle)))
            i = int(round(radius * np.sin(angle)))
            ring.append(float(pair[self.n1 // 2 + k, 0, self.n3 // 2 + i]))
        ring.append(ring[0])
        steps = [(ring[j + 1] - ring[j] + np.pi) % (2 * np.pi) - np.pi
                 for j in range(samples)]
        self.assertAlmostEqual(sum(steps), 0.0, places=6)

    def test_charges_superpose(self):
        """Two co-located unit vortices give the same phase as one of charge 2."""
        two_singles = self._create(np.array([[3, 3], [1, 1], [1, 1]]))
        one_double = self._create(np.array([[3], [1], [2]]))
        self.assertLess(float((two_singles - one_double).abs().max()), 1e-12)

    def test_accepts_a_flat_single_vortex_array(self):
        """A single vortex may be given as a flat (3,) array or a (3, 1) column."""
        flat = self._create(np.array([0, 0, 1]))
        shaped = self._create(np.array([[0], [0], [1]]))
        self.assertTrue(torch.equal(flat, shaped))

    def test_none_returns_none(self):
        """No vortices means no phase: the routine passes None straight through."""
        self.assertIsNone(self._create(None))

    def test_malformed_array_raises(self):
        """The input must contain x offsets, z offsets and charges."""
        with self.assertRaises(ValueError):
            self._create(np.array([[0, 1], [0, 1]]))

    def test_out_of_range_vortex_raises(self):
        """A vortex placed outside the grid is rejected rather than wrapped.

        Positions are grid indices measured from the centre, so an index equal to
        n1 is off the far edge; Python would otherwise index from the other end.
        """
        with self.assertRaises(ValueError):
            self._create(np.array([[self.n1], [0], [1]]))

    def test_imprinting_preserves_density(self):
        """A pure phase imprint must not change |ψ|."""
        from src.library.common_utils import CommonUtils as cu
        psi = torch.ones(self.n1, self.n2, self.n3, dtype=torch.cdouble)
        imprinted = cu.update_phase(psi, self._create(np.array([[0], [0], [1]])))
        assert_close(imprinted.abs(), psi.abs())


class TestVelocity3D(HarmonicFixture):
    def test_plane_wave_velocity_is_the_wavenumber(self):
        """A plane wave exp(i k x) flows at velocity k along x and nowhere else.

        k is taken from the momentum axis so it is exactly representable on the
        grid.
        """
        gx = self.space_grid[0]
        k = float(self.p1[2])
        psi = torch.exp(1j * k * gx).to(torch.cdouble)
        v1, v2, v3 = gpe3d.calculate_velocity3D(psi, self.p_grid)
        torch.testing.assert_close(v1, torch.full_like(gx, k), atol=1e-12, rtol=0)
        for transverse in (v2, v3):
            torch.testing.assert_close(transverse, torch.zeros_like(gx), atol=1e-12, rtol=0)

    def test_dilute_tail_does_not_produce_huge_velocities(self):
        """`density > 0` is essentially never false in floating point, so the
        cut has to be relative to the peak."""
        gx, gy, gz = self.space_grid
        k = float(self.p1[6])
        psi = (torch.exp(-(gx ** 2 + gy ** 2 + gz ** 2) / 2)
               * torch.exp(1j * k * gx)).to(torch.cdouble)
        components = gpe3d.calculate_velocity3D(psi, self.p_grid)
        for v in components:
            self.assertTrue(bool(torch.all(torch.isfinite(v))))
            # the true velocity is k; nothing anywhere may exceed it by much
            self.assertLess(float(v.abs().max()), 2.0 * abs(k))

    def test_velocity_is_zero_where_the_density_is_negligible(self):
        """In the dilute tail the velocity is set to exactly zero.

        The fixture is checked to actually contain such cells first, otherwise the
        assertion would hold vacuously. The floor exists because dividing the
        current by a near-zero density produces enormous spurious velocities.
        """
        gx, gy, gz = self.space_grid
        psi = (torch.exp(-(gx ** 2 + gy ** 2 + gz ** 2) / 2)
               * torch.exp(1j * float(self.p1[6]) * gx)).to(torch.cdouble)
        density = torch.abs(psi) ** 2
        empty = density < 1e-12 * density.max()
        self.assertTrue(bool(empty.any()))
        for v in gpe3d.calculate_velocity3D(psi, self.p_grid):
            self.assertEqual(float(v[empty].abs().max()), 0.0)

    def test_density_floor_is_configurable(self):
        """The mask follows relative density at any amplitude.

        Amplitude varies only along y. A periodic x phase therefore gives
        the same x velocity in every retained cell regardless of amplitude.
        """
        x, y, _ = self.space_grid
        envelope = torch.where(y < 0, 0.25, 1.0).to(x.dtype)
        wave = envelope * torch.exp(1j * self.p1[2] * x)
        for scale in (1e-4, 1., 1e4):
            for floor in (0.01, 0.1):
                with self.subTest(scale=scale, floor=floor):
                    vx, _, _ = gpe3d.calculate_velocity3D(scale * wave, self.p_grid,
                                                          density_floor=floor)
                    expected = torch.where(envelope.square() > floor, self.p1[2], 0.)
                    assert_close(vx, expected)

    def test_density_floor_boundary(self):
        """A site exactly at the relative threshold is excluded from the flow."""
        x, y, _ = self.space_grid
        wave = torch.where(y < 0, 0.5, 1.) * torch.exp(1j * self.p1[2] * x)
        # At x=0 the phase is exactly one. Use the measured peak for the ratio.
        threshold = 0.25 / float(wave.abs().square().max())
        vx, _, _ = gpe3d.calculate_velocity3D(wave, self.p_grid, density_floor=threshold)
        self.assertEqual(float(vx[self.n // 2, 0, 0]), 0.)
        self.assertAlmostEqual(float(vx[self.n // 2, -1, 0]), float(self.p1[2]), places=12)

    def test_real_state_has_zero_velocity(self):
        """A real state carries no current in any direction."""
        for v in gpe3d.calculate_velocity3D(self.psi, self.p_grid):
            self.assertLess(float(v.abs().max()), 1e-10)


class TestAngularMomentumVolumeElement(HarmonicFixture):
    def _vortex_state(self, charge=1):
        gx, gy, gz = self.space_grid
        rho = torch.sqrt(gx ** 2 + gy ** 2)
        psi = (rho ** abs(charge)
               * torch.exp(-(gx ** 2 + gy ** 2 + gz ** 2) / 2)
               * torch.exp(1j * charge * torch.atan2(gy, gx)))
        return gpe.normalize(psi.to(torch.cdouble), self.d_x)

    def test_charge_one_vortex_carries_one_hbar(self):
        """A charge-1 vortex carries Lz = 1 hbar per particle.

        The state is normalised, so this is the expectation value per particle and
        the answer is the quantum of circulation itself.
        """
        lz = gpe3d.angular_momentum(self._vortex_state(1), self.space_grid,
                                    self.p_grid, 3, self.d_x)
        self.assertAlmostEqual(float(lz), 1.0, places=3)

    def test_charge_two_vortex_carries_two_hbar(self):
        """A charge-2 vortex carries Lz = 2 hbar per particle."""
        lz = gpe3d.angular_momentum(self._vortex_state(2), self.space_grid,
                                    self.p_grid, 3, self.d_x)
        self.assertAlmostEqual(float(lz), 2.0, places=3)

    def test_negative_charge_reverses_the_sign(self):
        """Reversing the circulation reverses the sign of Lz."""
        lz = gpe3d.angular_momentum(self._vortex_state(-1), self.space_grid,
                                    self.p_grid, 3, self.d_x)
        self.assertAlmostEqual(float(lz), -1.0, places=3)

    def test_symmetric_real_state_carries_none(self):
        """A real, symmetric state carries no angular momentum about any axis."""
        for component in (1, 2, 3):
            lz = gpe3d.angular_momentum(self.psi, self.space_grid, self.p_grid,
                                        component, self.d_x)
            self.assertAlmostEqual(float(lz), 0.0, places=8)

    def test_scales_with_the_volume_element(self):
        """Omitting d_x inflates the expectation value by 1/d_x."""
        state = self._vortex_state(1)
        with_dx = gpe3d.angular_momentum(state, self.space_grid, self.p_grid, 3, self.d_x)
        unit = gpe3d.angular_momentum(state, self.space_grid, self.p_grid, 3, 1.0)
        self.assertAlmostEqual(float(with_dx), float(unit) * self.d_x, places=12)

    def test_invalid_component_raises(self):
        """Components run 1-3; 4 is rejected."""
        with self.assertRaises(ValueError):
            gpe3d.angular_momentum(self.psi, self.space_grid, self.p_grid, 4, self.d_x)


class TestColumnDensitySpacing(unittest.TestCase):
    def test_nonuniform_column_density(self):
        """Each projection sums all planes and preserves integrated particle number."""
        shape, dx = (4, 5, 6), (0.25, 0.5, 0.75)
        x, y, z = np.indices(shape)
        field = (1 + x + 2 * y) + 1j * (z + x * y)
        density = field.real**2 + field.imag**2
        psi = torch.from_numpy(field)
        for axis, spacing in enumerate(dx):
            with self.subTest(axis=axis + 1):
                expected = torch.from_numpy(density.sum(axis=axis))
                assert_close(gpe3d.column_density(psi, axis + 1), expected)
                column = gpe3d.column_density(psi, axis + 1, d_axis=spacing)
                assert_close(column, spacing * expected)
                total = float(column.sum()) * np.prod(dx) / spacing
                self.assertAlmostEqual(total, density.sum() * np.prod(dx), places=10)

    def test_default_is_a_bare_sum(self):
        """Without a spacing the reduction is a plain sum over the axis.

        For a uniform state on a length-4 axis that is 4, which is a count of grid
        points rather than a physical integral.
        """
        psi = torch.ones(4, 5, 6, dtype=torch.cdouble)
        self.assertAlmostEqual(float(gpe3d.column_density(psi, 1)[0, 0]), 4.0, places=12)

    def test_spacing_turns_it_into_a_line_integral(self):
        """Passing d_axis multiplies by the spacing, giving an integral.

        4 points at spacing 0.25 integrate to 1: the same data, now independent of
        the resolution.
        """
        psi = torch.ones(4, 5, 6, dtype=torch.cdouble)
        column = gpe3d.column_density(psi, 1, d_axis=0.25)
        self.assertAlmostEqual(float(column[0, 0]), 1.0, places=12)

    def test_each_axis_reduces_the_right_dimension(self):
        """Each axis choice removes its own dimension.

        The grid is 4x5x6, so all three results have different shapes and a routine
        that always reduced the same axis cannot pass.
        """
        psi = torch.ones(4, 5, 6, dtype=torch.cdouble)
        self.assertEqual(gpe3d.column_density(psi, 1).shape, (5, 6))
        self.assertEqual(gpe3d.column_density(psi, 2).shape, (4, 6))
        self.assertEqual(gpe3d.column_density(psi, 3).shape, (4, 5))


class TestVelocity2DPlane(HarmonicFixture):
    """calculate_velocity2D takes the wavefunction, not its phase."""

    def test_plane_wave_along_x(self):
        """Recover the signed x velocity at every point for both flow directions.

        Checking both components distinguishes angles zero and pi, whose
        sines vanish for opposite directions of travel.
        """
        gx = self.space_grid[0]
        for k in (float(self.p1[3]), float(self.p1[-3])):
            with self.subTest(k=k):
                speed, angle = gpe2d.calculate_velocity2D(torch.exp(1j * k * gx), self.p_grid)
                torch.testing.assert_close(speed, torch.full_like(gx, abs(k)), atol=1e-12, rtol=0)
                torch.testing.assert_close(speed * angle.cos(), torch.full_like(gx, k),
                                           atol=1e-12, rtol=0)
                torch.testing.assert_close(speed * angle.sin(), torch.zeros_like(gx),
                                           atol=1e-12, rtol=0)

    def test_plane_wave_along_z_is_the_second_in_plane_component(self):
        """The model plane is x–z, so a z-dependent phase must register and a
        y-dependent one must not."""
        _, gy, gz = self.space_grid
        k = float(self.p3[3])
        mod_z, angle_z = gpe2d.calculate_velocity2D(
            torch.exp(1j * k * gz).to(torch.cdouble), self.p_grid)
        mod_y, _ = gpe2d.calculate_velocity2D(
            torch.exp(1j * k * gy).to(torch.cdouble), self.p_grid)
        torch.testing.assert_close(mod_z, torch.full_like(gz, abs(k)), atol=1e-12, rtol=0)
        self.assertLess(float(mod_y.abs().max()), 1e-9)
        # flow along +z is a quarter turn from +x
        torch.testing.assert_close(angle_z, torch.full_like(gz, np.pi / 2), atol=1e-12, rtol=0)

    def test_agrees_with_the_three_dimensional_routine(self):
        """The 2-D speed is the x-z magnitude of the 3-D velocity.

        The state carries flow along both in-plane axes, so the comparison is a
        real one rather than a single component matching by coincidence.
        """
        gx, _, gz = self.space_grid
        psi = (self.psi * torch.exp(1j * (0.7 * gx + 0.3 * gz))).to(torch.cdouble)
        mod, _ = gpe2d.calculate_velocity2D(psi, self.p_grid)
        v1, _, v3 = gpe3d.calculate_velocity3D(psi, self.p_grid)
        assert_close(mod, torch.sqrt(v1 ** 2 + v3 ** 2), atol=1e-14, rtol=0)

    def test_real_state_is_at_rest(self):
        """A real state has zero speed in the plane."""
        mod, _ = gpe2d.calculate_velocity2D(self.psi, self.p_grid)
        self.assertLess(float(mod.abs().max()), 1e-10)


class VortexPairFixture(unittest.TestCase):
    """A vortex dipole with known velocity away from the two singularities.

    The finite box creates a mismatch at the periodic seam. Use a fixed
    interior region to compare boxes at the same spatial resolution.
    """

    device = 'cpu'
    n, length, xi, d = 256, 40., 0.8, 4.
    mid = 2

    @classmethod
    def pair(cls, length, n):
        """Return the wave, momentum grids, exact planar flow and core distances."""
        shape = (n, 4, n)
        lengths = (length, length / 4, length)
        dx = [size / count for size, count in zip(lengths, shape)]
        dp = [2 * np.pi / size for size in lengths]
        origin = [-size / 2 for size in lengths]
        *_, (x, _, z), p_grid = gpe.init_grid(origin, dx, dp, *shape, cls.device)
        r1 = torch.hypot(x - cls.d, z)
        r2 = torch.hypot(x + cls.d, z)
        theta = torch.atan2(z, x - cls.d) - torch.atan2(z, x + cls.d)
        wave = torch.tanh(r1 / cls.xi) * torch.tanh(r2 / cls.xi) * torch.exp(1j * theta)
        vx = -z / r1.square() + z / r2.square()
        vz = (x - cls.d) / r1.square() - (x + cls.d) / r2.square()
        return wave, p_grid, x, z, vx, vz, torch.minimum(r1, r2)

    @classmethod
    def setUpClass(cls):
        cls.large = cls.pair(cls.length, cls.n)
        cls.small = cls.pair(20., 128)

    def setUp(self):
        self.psi, self.p_grid, self.gx, self.gz, self.vx, self.vz, _ = self.large
        self.psi = self.psi.clone()

    def interior(self, pair, bound):
        """Exclude cores and the outer box where periodic images dominate."""
        _, _, x, z, _, _, distance = pair
        return ((distance > 3 * self.xi) & (x.abs() < bound) & (z.abs() < bound))[:, self.mid, :]

    def relative_error(self, mod, pair, bound):
        """Measure pointwise relative speed error on the selected midplane."""
        expected = torch.hypot(pair[4], pair[5])[:, self.mid, :]
        mask = self.interior(pair, bound)
        return (mod[:, self.mid, :][mask] / expected[mask] - 1).abs()


class TestVelocityAgainstAnalyticVortexPair(VortexPairFixture):
    def test_magnitude_matches_the_analytic_field(self):
        """Bound typical and worst local speed errors away from the cores."""
        mod, _ = gpe2d.calculate_velocity2D(self.psi, self.p_grid)
        error = self.relative_error(mod, self.large, self.length / 4)
        self.assertLess(float(error.median()), 0.05)
        self.assertLess(float(error.quantile(0.9)), 0.20)
        self.assertLess(float(error.quantile(0.99)), 0.30)
        self.assertLess(float(error.max()), 0.35)

    def test_error_shrinks_as_the_box_grows(self):
        """Moving the periodic seam farther away reduces error at fixed spacing."""
        errors = []
        for pair in (self.small, self.large):
            speed, _ = gpe2d.calculate_velocity2D(pair[0].clone(), pair[1])
            errors.append(float(self.relative_error(speed, pair, 6).median()))
        self.assertLess(errors[1], errors[0] / 3.0, msg=f"median errors {errors}")

    def test_direction_matches_the_analytic_field(self):
        """Bound the wrapped angular error in radians across the interior."""
        _, angle = gpe2d.calculate_velocity2D(self.psi, self.p_grid)
        expected = torch.atan2(self.vz, self.vx)
        delta = (angle - expected + np.pi) % (2 * np.pi) - np.pi
        error = delta[:, self.mid, :][self.interior(self.large, self.length / 4)].abs()
        self.assertLess(float(error.median()), 0.05)
        self.assertLess(float(error.quantile(0.99)), 0.48)
        self.assertLess(float(error.max()), 0.55)

    def test_circulation_counts_enclosed_charge(self):
        """Contours around either core give opposite signs, both or neither give zero."""
        vx, _, vz = gpe3d.calculate_velocity3D(self.psi, self.p_grid)
        dx = self.length / self.n
        theta = torch.arange(200, dtype=torch.float64, device=self.device) * (2 * np.pi / 200)
        for centre, radius, charge in ((self.d, 3.75, 1), (-self.d, 3.75, -1),
                                       (0, 7, 0), (0, 2, 0)):
            with self.subTest(centre=centre, radius=radius):
                i = self.n // 2 + round(centre / dx) + (radius / dx * theta.cos()).round().long()
                k = self.n // 2 + (radius / dx * theta.sin()).round().long()
                tangent = -vx[i, self.mid, k] * theta.sin() + vz[i, self.mid, k] * theta.cos()
                total = float(tangent.mean()) * radius * 2 * np.pi
                self.assertAlmostEqual(total, 2 * np.pi * charge, delta=0.1)

    def test_differentiating_the_wrapped_phase_is_far_worse(self):
        """Regression guard for the branch-cut defect.

        Taking the gradient of angle(psi) instead of using Im(psi* grad psi)
        rings globally, because a spectral derivative of the 2*pi jump is not a
        local operation. How bad it gets depends on how much of the box the cut
        spans — on a box 2.5x the vortex separation (the realistic case, built
        here) it is over 100%, on a 10x box around 10% — so the guard is the
        *ratio* between the two routes rather than an absolute figure.
        """
        psi, p_grid = self.small[0].clone(), self.small[1]

        def median_error(mod):
            return float(self.relative_error(mod, self.small, 6).median())

        from_psi, _ = gpe2d.calculate_velocity2D(psi, p_grid)

        axes = gpe._broadcast_momentum_axes(p_grid, 3, zero_nyquist=True)
        phase_f = torch.fft.fftn(torch.angle(psi))
        gradx = torch.fft.ifftn(1j * axes[0] * phase_f).real
        gradz = torch.fft.ifftn(1j * axes[2] * phase_f).real
        from_phase = torch.sqrt(gradx ** 2 + gradz ** 2)

        psi_error, phase_error = median_error(from_psi), median_error(from_phase)
        self.assertLess(psi_error, 0.10)
        self.assertGreater(phase_error, 1.0)
        self.assertGreater(phase_error, 10 * psi_error,
                           msg=f"psi route {psi_error:.3%}, phase route {phase_error:.3%}")

    def test_no_nan_when_a_core_sits_exactly_on_a_grid_point(self):
        """psi = 0 there; the old phase extraction returned NaN, and a single
        NaN spreads over the entire array through the FFT."""
        rho = torch.sqrt(self.gx ** 2 + self.gz ** 2)
        centred = (torch.tanh(rho / self.xi)
                   * torch.exp(1j * torch.atan2(self.gz, self.gx))).to(torch.cdouble)
        self.assertTrue(bool((torch.abs(centred) == 0).any()),
                        msg="fixture should place a node exactly on a grid point")
        mod, angle = gpe2d.calculate_velocity2D(centred, self.p_grid)
        self.assertTrue(torch.isfinite(mod).all().item())
        self.assertTrue(torch.isfinite(angle).all().item())
        self.assertEqual(float(mod[centred == 0].abs().max()), 0.)


class TestExtractPhase(unittest.TestCase):
    def test_agrees_with_the_logarithmic_form_away_from_nodes(self):
        """Away from nodes the result matches the older Im(log(psi/|psi|)) form.

        The two agree everywhere the old form was defined; the tests below cover
        the nodes, where it was not.
        """
        psi = torch.randn(6, 5, 4, dtype=torch.cdouble, generator=torch.Generator().manual_seed(0))
        legacy = torch.imag(torch.log(psi / torch.sqrt(torch.abs(psi) ** 2)))
        assert_close(cu.extract_phase(psi), legacy)

    def test_is_finite_at_a_node(self):
        """At a node the phase is 0 rather than NaN.

        The phase is genuinely undefined where psi = 0, so a convention is needed;
        returning NaN would spread through the next FFT and destroy the field.
        """
        nodes = [complex(x, y) for x in (0., -0.) for y in (0., -0.)]
        psi = torch.tensor(nodes, dtype=torch.cdouble)
        assert_close(cu.extract_phase(psi), torch.zeros_like(psi.real), atol=0, rtol=0)

    def test_is_wrapped_to_the_principal_branch(self):
        """Every value lies in (-pi, pi]."""
        rng = torch.Generator().manual_seed(1)
        phase = cu.extract_phase(torch.randn(500, dtype=torch.cdouble, generator=rng))
        self.assertLessEqual(float(phase.max()), np.pi)
        self.assertGreater(float(phase.min()), -np.pi)

    def test_negative_real_axis(self):
        """Both signs of imaginary zero on the negative real axis map to positive pi."""
        for dtype in (torch.cfloat, torch.cdouble):
            psi = torch.tensor([complex(-1., 0.), complex(-1., -0.)], dtype=dtype)
            assert_close(cu.extract_phase(psi), torch.full_like(psi.real, np.pi), atol=0, rtol=0)

    def test_recovers_an_imprinted_phase(self):
        """Imprinting a phase and extracting it returns the original.

        The imprinted values stay inside the principal branch, so the round trip is
        exact rather than defined only up to 2*pi.
        """
        gx = torch.linspace(-1.0, 1.0, 16, dtype=torch.float64)
        imprinted = cu.update_phase(torch.ones(16, dtype=torch.cdouble), gx)
        assert_close(cu.extract_phase(imprinted), gx)

    def test_output_is_real(self):
        """The extracted phase is a real tensor, not a complex one."""
        psi = torch.randn(4, 4, dtype=torch.cdouble, generator=torch.Generator().manual_seed(2))
        self.assertFalse(torch.is_complex(cu.extract_phase(psi)))


class TestDarkSolitonValidation(unittest.TestCase):
    def setUp(self):
        self.n1, self.n2, self.n3 = 16, 4, 16
        self.x1 = torch.linspace(-4, 4, self.n1, dtype=torch.float64)
        self.x3 = torch.linspace(-4, 4, self.n3, dtype=torch.float64)

    def _make(self, **kwargs):
        return gpe2d.create_dark_soliton(self.x1, self.x3, self.n1, self.n2, self.n3,
                                         device=torch.device('cpu'), **kwargs)

    def test_mismatched_widths_raise(self):
        """Two positions with one width is rejected.

        The per-soliton lists have to line up; silently reusing the single width
        would imprint a soliton the configuration never asked for.
        """
        with self.assertRaises(ValueError):
            self._make(positions=[0.0, 1.0], widths=[1.0], axes=[1, 1])

    def test_mismatched_axes_raise(self):
        """Two positions with one axis is rejected."""
        with self.assertRaises(ValueError):
            self._make(positions=[0.0, 1.0], widths=[1.0, 1.0], axes=[1])

    def test_mismatched_greyness_raises(self):
        """Greyness, when given, must have one entry per soliton."""
        with self.assertRaises(ValueError):
            self._make(positions=[0.0, 1.0], widths=[1.0, 1.0], axes=[1, 1],
                       greyness=[0.0])

    def test_invalid_parameters(self):
        """Reject nonfinite positions, nonpositive widths and angles outside [0, pi/2)."""
        invalid = (float('nan'), float('inf'), -float('inf'))
        cases = {'positions': invalid, 'widths': (*invalid, 0., -0.1),
                 'greyness': (*invalid, -0.1, np.pi / 2, np.pi)}
        for name, values in cases.items():
            for value in values:
                args = dict(positions=[0.], widths=[1.], axes=[1], greyness=[0.])
                args[name] = [value]
                with self.subTest(parameter=name, value=value), self.assertRaises(ValueError):
                    self._make(**args)

    def test_matched_lengths_are_accepted(self):
        """Lists of equal length are accepted and produce a mask of the grid's shape."""
        mask = self._make(positions=[0.0, 1.0], widths=[1.0, 1.0], axes=[1, 3],
                          greyness=[0.0, 0.3])
        self.assertEqual(mask.shape, (self.n1, self.n2, self.n3))


requires_cuda = unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")


@requires_cuda
class TestEnergyCUDA(TestEnergyAllocation):
    device = 'cuda'


@requires_cuda
class TestChemicalPotentialCUDA(TestChemicalPotential):
    device = 'cuda'


@requires_cuda
class TestSplitStepCUDA(TestSplitStepNorm):
    device = 'cuda'


@requires_cuda
class TestSGPECUDA(TestSGPEStep):
    device = 'cuda'

    def test_sgpe_cpu_cuda_parity(self):
        """Damped trajectories agree across devices for the same initial state."""
        initial = self.psi * torch.exp(1j * self.p1[1] * self.space_grid[0])
        states = []
        for device in ('cpu', 'cuda'):
            psi = initial.to(device).clone()
            potential, p_sq = self.V.to(device), self.p_sq.to(device)
            for _ in range(50):
                psi = gpe.sgpe_step(psi, potential, 1.8, 0.04, 0.005, p_sq, self.d_x)
            self.assertEqual(psi.device, potential.device)
            states.append(psi.cpu())
        assert_close(*states, atol=1e-11, rtol=1e-11)


@requires_cuda
class TestThermalNoiseCUDA(TestThermalNoise):
    device = 'cuda'


@requires_cuda
class TestVelocityCUDA(TestVelocity3D):
    device = 'cuda'


@requires_cuda
class TestVortexPairCUDA(TestVelocityAgainstAnalyticVortexPair):
    device = 'cuda'


if __name__ == '__main__':
    unittest.main()
