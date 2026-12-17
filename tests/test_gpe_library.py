"""Cartesian GPE operators tested against independent analytical solutions.

Use small periodic grids so a spectral derivative can be checked at every
sample. The companion physics suite covers longer simulations and the SGPE.
"""
import cmath
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.library.common_utils import CommonUtils as cu
from src.library.gpe_library import GPE2DLibrary as gpe2d
from src.library.gpe_library import GPE3DLibrary as gpe3d
from src.library.gpe_library import GPELibrary as gpe


def assert_close(actual, expected, *, atol=1e-12, rtol=1e-12):
    """Check shape, dtype and device as well as double-precision values."""
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


LENGTHS = (8, 3, 4)


def spectral_grid(dim, device):
    """Build independent FFT inputs so grid bugs cannot cancel out in operator tests."""
    shape = (16, 12, 10)[:dim]
    axes, p = [], []
    for n, length in zip(shape, LENGTHS):
        dx = length / n
        axes.append((torch.arange(n, device=device, dtype=torch.float64) - n // 2) * dx)
        p.append(math.tau * torch.fft.fftfreq(n, dx, device=device, dtype=torch.float64))
    p_sq = sum(axis.square() for axis in torch.meshgrid(*p, indexing="ij"))
    return torch.meshgrid(*axes, indexing="ij"), p, p_sq


def plane_wave(grid, modes):
    """Return an exactly periodic wave and its physical wave vector."""
    k = tuple(math.tau * m / length for m, length in zip(modes, LENGTHS))
    phase = sum(ki * xi for ki, xi in zip(k, grid))
    return torch.exp(1j * phase), k


class TestInitGrid(unittest.TestCase):
    """Verify all nine grid outputs, including the order of FFT frequencies."""

    device = "cpu"

    def check_grid(self, shape):
        """Different spacings and origins expose swapped and reused axes."""
        origin = (-2.25, 0.5, -1.0)
        dx = (0.25, 0.5, 0.75)
        dp = [math.tau / (n * h) for n, h in zip(shape, dx)]
        result = gpe.init_grid(origin, dx, dp, *shape, device=self.device)
        x1, x2, x3, p1, p2, p3, p_sq, space, momentum = result
        self.assertEqual(len(space), 3)
        self.assertEqual(len(momentum), 3)
        expected_sq = torch.zeros(shape, dtype=torch.float64, device=self.device)
        for i, n in enumerate(shape):
            x = origin[i] + dx[i] * torch.arange(n, dtype=torch.float64, device=self.device)
            p = math.tau * torch.fft.fftfreq(n, dx[i], dtype=torch.float64, device=self.device)
            view = [1, 1, 1]
            view[i] = n
            assert_close((x1, x2, x3)[i], x)
            assert_close((p1, p2, p3)[i], p)
            assert_close(space[i], x.reshape(view).expand(shape))
            assert_close(momentum[i], p.reshape(view).expand(shape))
            expected_sq += p.reshape(view).square()
        assert_close(p_sq, expected_sq)

    def test_even_grid(self):
        """An even grid includes the negative Nyquist mode in kinetic energy."""
        self.check_grid((8, 6, 10))

    def test_odd_grid(self):
        """Odd axes retain their highest positive mode, including on mixed grids."""
        for shape in ((5, 7, 9), (8, 5, 6), (6, 8, 1)):
            with self.subTest(shape=shape):
                self.check_grid(shape)


class TestModGradPsi(unittest.TestCase):
    """Check spectral differentiation on the complete periodic domain."""

    device = "cpu"

    def test_constant_gradient(self):
        """A constant complex field has zero gradient even at the periodic seam."""
        for dim in (1, 2, 3):
            with self.subTest(dim=dim):
                grid, p, _ = spectral_grid(dim, self.device)
                psi = torch.full_like(grid[0], 2 - 3j, dtype=torch.cdouble)
                assert_close(gpe.mod_grad_psi(psi, p), torch.zeros_like(grid[0]))

    def test_periodic_real_gradient(self):
        """A product of cosines has spatially varying partials with both signs."""
        for dim in (1, 2, 3):
            with self.subTest(dim=dim):
                grid, p, _ = spectral_grid(dim, self.device)
                k = (math.pi / 2, math.tau / 3, 1.5 * math.pi)[:dim]
                factors = [torch.cos(ki * x) for ki, x in zip(k, grid)]
                partials = [
                    -ki * torch.sin(ki * grid[i]) * math.prod(factors[:i] + factors[i + 1:])
                    for i, ki in enumerate(k)
                ]
                expected = torch.linalg.vector_norm(torch.stack(partials), dim=0)
                assert_close(gpe.mod_grad_psi(math.prod(factors), p), expected)

    def test_complex_gradient(self):
        """A travelling wave has |grad psi| = |A| |k| at every sample."""
        for dim in (1, 2, 3):
            with self.subTest(dim=dim):
                grid, p, _ = spectral_grid(dim, self.device)
                wave, k = plane_wave(grid, (2, -1, 3)[:dim])
                expected = torch.full_like(grid[0], 5 * math.hypot(*k))
                for axes in (p, torch.meshgrid(*p, indexing="ij")):
                    assert_close(gpe.mod_grad_psi((3 + 4j) * wave, axes), expected)

    def test_nyquist_first_derivative_only(self):
        """Alternating samples have zero first derivative but finite kinetic energy."""
        grid, p, p_sq = spectral_grid(1, self.device)
        psi = torch.cos(math.tau * grid[0])
        saved = p[0].clone()
        assert_close(gpe.mod_grad_psi(psi, p), torch.zeros_like(psi))
        assert_close(p[0], saved)
        phase = cmath.exp(-0.5j * 0.1 * math.tau**2)
        assert_close(gpe.p_evolution(psi.to(torch.cdouble), 0.1, p_sq), phase * psi)

    def test_highest_odd_mode(self):
        """An odd grid has no Nyquist bin to suppress in a first derivative."""
        x = torch.arange(9, dtype=torch.float64, device=self.device) * (math.tau / 9)
        p = torch.fft.fftfreq(9, d=1 / 9, dtype=torch.float64, device=self.device)
        assert_close(gpe.mod_grad_psi(torch.exp(4j * x), [p]), torch.full_like(x, 4))


class TestEvolution(unittest.TestCase):
    """Check the individual propagators, their composition and normalization."""

    device = "cpu"

    def setUp(self):
        """Use a nonuniform complex field with a known squared norm of 11.5."""
        self.psi = torch.tensor([[1 + 1j, 2], [0.5 - 0.5j, -1 + 2j]],
                                dtype=torch.cdouble, device=self.device)

    def test_normalize(self):
        """Normalization rescales every amplitude equally and preserves its phase."""
        for volume in (0.25, 1.0, 1.7):
            with self.subTest(volume=volume):
                expected = self.psi / math.sqrt(11.5 * volume)
                result = gpe.normalize(self.psi.clone(), volume)
                assert_close(result, expected)
                self.assertAlmostEqual(float(volume * result.abs().square().sum()), 1, places=12)
                assert_close(gpe.normalize(result, volume), expected)
                assert_close(gpe.normalize(7 * self.psi, volume), expected)

    def test_zero_norm(self):
        """The documented unguarded zero-norm case produces NaNs at every site."""
        result = gpe.normalize(torch.zeros_like(self.psi), 0.25)
        self.assertTrue(torch.isnan(result).all().item())

    def test_x_evolution(self):
        """A real potential rotates phase by the requested fraction of a timestep."""
        potential = self.psi.real * math.pi
        dt = 0.5
        for factor in (None, 0, 0.25, 0.5, 1):
            with self.subTest(factor=factor):
                args = () if factor is None else (factor,)
                angle = dt * (0.5 if factor is None else factor) * potential
                expected = self.psi * torch.complex(angle.cos(), -angle.sin())
                actual = cu.x_evolution(self.psi.clone(), potential, dt, *args)
                assert_close(actual, expected)
                assert_close(actual.abs(), self.psi.abs())

    def test_absorbing_potential(self):
        """A negative imaginary potential attenuates amplitude exponentially."""
        loss = -2j * torch.ones_like(self.psi)
        expected = self.psi * math.exp(-0.3)
        assert_close(cu.x_evolution(self.psi, loss, 0.3), expected)

    def test_p_evolution(self):
        """Each Fourier mode gains its own kinetic phase while the DC term stays fixed."""
        for dim in (1, 2, 3):
            with self.subTest(dim=dim):
                grid, _, p_sq = spectral_grid(dim, self.device)
                dt = 0.23
                psi = torch.full_like(p_sq, 1 - 0.5j, dtype=torch.cdouble)
                expected = psi.clone()
                for amplitude, modes in ((2j, (1, -2, 3)), (-0.75, (-3, 1, 2))):
                    wave, k = plane_wave(grid, modes[:dim])
                    psi += amplitude * wave
                    expected += amplitude * wave * cmath.exp(-0.5j * dt * math.hypot(*k)**2)
                actual = gpe.p_evolution(psi.clone(), dt, p_sq)
                assert_close(actual, expected)
                assert_close(gpe.p_evolution(actual, -dt, p_sq), psi)
                assert_close(gpe.p_evolution(psi.clone(), 0, p_sq), psi)

    def test_split_step_reversibility(self):
        """A symmetric step in a fixed real trap is undone by stepping backwards."""
        (x, y, z), _, p_sq = spectral_grid(3, self.device)
        trap = 0.5 * (x.square() + 2 * y.square() + 3 * z.square())
        psi = torch.exp(-trap + 1j * (x - z))
        forward = gpe.split_step_step(psi.clone(), trap, 0.12, p_sq, 0.05)
        assert_close(gpe.split_step_step(forward, trap, -0.12, p_sq, 0.05), psi)
        assert_close(gpe.split_step_step(psi.clone(), trap, 0, p_sq, 0.05), psi)

    def test_split_step_convergence(self):
        """Halving dt should quarter the global error for the harmonic ground state.

        The exact state gains the phase exp(-it/2). A wide, finely sampled box
        keeps spatial truncation below the time error at both resolutions.
        """
        x = torch.arange(-64, 64, dtype=torch.float64, device=self.device) / 8
        p = math.tau * torch.fft.fftfreq(128, d=0.125, dtype=x.dtype, device=self.device)
        trap = x.square() / 2
        initial = torch.exp(-trap).to(torch.cdouble)
        exact = initial * cmath.exp(-0.5j)
        errors = []
        for steps in (10, 20):
            psi = initial.clone()
            for _ in range(steps):
                psi = gpe.split_step_step(psi, trap, 1 / steps, p.square(), 0.125)
            errors.append(float(torch.linalg.norm(psi - exact) / torch.linalg.norm(exact)))
        self.assertLess(errors[1], 5e-4)
        self.assertGreater(errors[1], 0)
        self.assertAlmostEqual(errors[0] / errors[1], 4, delta=0.05)


class TestObservables(unittest.TestCase):
    """Use exact densities and currents to test the reported observables."""

    device = "cpu"

    def test_density_peak(self):
        """Find the largest modulus squared on a rectangular grid, including edges."""
        shape = (5, 7, 9)
        for index, value, density in (
            ((0, 0, 0), 7, 49),
            ((0, 4, 8), -6, 36),
            ((3, 2, 7), 3 + 4j, 25),
            ((4, 6, 8), -5j, 25),
        ):
            with self.subTest(index=index):
                psi = torch.zeros(shape, dtype=torch.cdouble, device=self.device)
                psi[1, 1, 1] = 4
                psi[index] = value
                peak, position = gpe.calculate_density_peak(psi)
                assert_close(peak, psi.real.new_tensor(density))
                self.assertEqual(position, index)

    def test_density_peak_ties(self):
        """Ties select the first maximum in row-major order, even away from the origin."""
        psi = torch.full((5, 7, 9), 2, dtype=torch.cdouble, device=self.device)
        peak, position = gpe.calculate_density_peak(psi)
        assert_close(peak, psi.real.new_tensor(4))
        self.assertEqual(position, (0, 0, 0))
        psi[2, 0, 0] = -5
        psi[1, 6, 8] = 5j
        peak, position = gpe.calculate_density_peak(psi)
        assert_close(peak, psi.real.new_tensor(25))
        self.assertEqual(position, (1, 6, 8))

    def test_rms_radius(self):
        """Two occupied points at distances 0 and 4 have density weights 1 and 4."""
        grid, _, p_sq = spectral_grid(3, self.device)
        psi = torch.zeros_like(p_sq, dtype=torch.cdouble)
        psi[0, 0, 0] = 1
        psi[8, 0, 0] = 2j
        # The second point is 4 units away along x.
        for scale in (1, 3):
            rms = gpe2d.rms_radius(scale * psi, [-4, -1.5, -2], grid)
            assert_close(rms, p_sq.new_tensor(math.sqrt(64 / 5)))

    def test_column_density(self):
        """A uniform state integrates to density times length along each axis."""
        shape = (5, 6, 7)
        psi = torch.full(shape, 3 + 4j, dtype=torch.cdouble, device=self.device)
        for i, n in enumerate(shape):
            with self.subTest(axis=i + 1):
                expected = psi.real.new_full(shape[:i] + shape[i + 1:], 25 * n)
                assert_close(gpe3d.column_density(psi, axis=i + 1), expected)
                assert_close(gpe3d.column_density(psi, axis=i + 1, d_axis=0.3), 0.3 * expected)

    def test_cross_section_plane(self):
        """A density ramp distinguishes both boundaries and the default middle slice."""
        ramp = torch.arange(5 * 6 * 7, dtype=torch.float64, device=self.device).reshape(5, 6, 7)
        psi = torch.complex(ramp, torch.ones_like(ramp))
        density = ramp.square() + 1
        for i, n in enumerate(psi.shape):
            for index in (None, 0, 1, n - 1):
                with self.subTest(axis=i + 1, index=index):
                    expected = density.select(i, n // 2 if index is None else index)
                    assert_close(gpe3d.cross_section_plane(psi, axis=i + 1, index=index), expected)

    def test_invalid_density_axis(self):
        """Column and plane selectors use one-based axes and reject negative indices."""
        psi = torch.ones((3, 4, 5), dtype=torch.cdouble, device=self.device)
        for fn in (gpe3d.column_density, gpe3d.cross_section_plane):
            for axis in (-1, 0, 4):
                with self.subTest(method=fn.__name__, axis=axis), self.assertRaises(ValueError):
                    fn(psi, axis=axis)

    def test_velocity(self):
        """Every point of a plane wave flows with the same signed wave vector."""
        grid, p, _ = spectral_grid(3, self.device)
        for modes in ((0, 0, 0), (1, 0, 0), (-2, 1, 3)):
            with self.subTest(modes=modes):
                wave, k = plane_wave(grid, modes)
                velocity = gpe3d.calculate_velocity3D(2j * wave, torch.meshgrid(*p, indexing="ij"))
                self.assertEqual(len(velocity), 3)
                for actual, ki in zip(velocity, k):
                    assert_close(actual, torch.full_like(grid[0], ki))

    def test_angular_momentum(self):
        """A unit vortex carries signed angular momentum only along its own axis.

        Cyclic transverse coordinates give a right-handed vortex about x, y
        or z. The Gaussian confines the state well inside the periodic box.
        """
        x = torch.arange(-16, 16, dtype=torch.float64, device=self.device) * 0.5
        p = math.tau * torch.fft.fftfreq(32, 0.5, dtype=x.dtype, device=self.device)
        grid = torch.meshgrid(x, x, x, indexing="ij")
        momenta = torch.meshgrid(p, p, p, indexing="ij")
        envelope = torch.exp(-0.5 * sum(r.square() for r in grid))
        for axis in range(3):
            for charge in (-1, 1):
                transverse = grid[(axis + 1) % 3] + 1j * charge * grid[(axis + 2) % 3]
                psi = transverse * envelope
                psi = psi / (math.sqrt(0.125) * torch.linalg.norm(psi))
                for component in range(3):
                    with self.subTest(axis=axis + 1, charge=charge, component=component + 1):
                        actual = gpe3d.angular_momentum(psi, grid, momenta, component + 1, 0.125)
                        expected = charge if component == axis else 0
                        assert_close(actual, x.new_tensor(expected), atol=1e-8)

    def test_invalid_angular_component(self):
        """Angular momentum rejects component zero instead of wrapping it to z."""
        grid, p, _ = spectral_grid(3, self.device)
        with self.assertRaises(ValueError):
            gpe3d.angular_momentum(grid[0].to(torch.cdouble), grid, p, 0, 0.05)


class TestVortices(unittest.TestCase):
    """Measure winding using closed loops that avoid the phase singularity."""

    device = "cpu"

    def setUp(self):
        """Place every core on a half-unit grid with distinct axis lengths."""
        self.shape = (24, 20, 16)
        self.axes = tuple(
            (torch.arange(n, device=self.device, dtype=torch.float64) - n // 2) / 2
            for n in self.shape
        )
        self.center = (0.5, -1.0, 0.0)
        self.indices = [n // 2 + int(2 * c) for n, c in zip(self.shape, self.center)]

    def check_winding(self, phase, core, a, b, charge):
        """Sum wrapped increments around the eight neighbours of a grid point."""
        self.assertEqual(phase.shape, self.shape)
        self.assertEqual(phase.dtype, torch.float64)
        self.assertEqual(phase.device, self.axes[0].device)
        self.assertTrue(torch.isfinite(phase).all().item())
        loop = []
        for da, db in ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)):
            point = list(core)
            point[a] += da
            point[b] += db
            loop.append(phase[tuple(point)])
        values = torch.stack(loop)
        steps = torch.roll(values, -1) - values
        winding = torch.angle(torch.exp(1j * steps)).sum()
        self.assertAlmostEqual(winding.item(), math.tau * charge, places=10)

    def test_planar_vortices(self):
        """Opposite charges at specified x-z index offsets wind in opposite directions."""
        args = (*self.axes, *self.shape, self.device)
        self.assertIsNone(gpe2d.create_vortices(None, *args))
        for count in (1, 2):
            with self.subTest(count=count):
                vortices = np.array([[0, 5], [0, -4], [1, -1]])[:, :count]
                phase = gpe2d.create_vortices(vortices, *args)
                for dx, dz, q in vortices.T:
                    self.check_winding(phase, [12 + dx, 10, 8 + dz], 0, 2, q)

    def test_repetitive_imprint(self):
        """Reapplying a quarter-turn twice negates the original complex field."""
        psi = torch.tensor([1 + 2j, 3 - 1j], dtype=torch.cdouble, device=self.device)
        phase = psi.real.new_tensor([math.pi / 2, -math.pi / 2])
        once = gpe2d.repetitive_imprint(psi.clone(), phase)
        assert_close(once, psi.new_tensor([-2 + 1j, -1 - 3j]))
        assert_close(gpe2d.repetitive_imprint(once, phase), -psi)

    def test_vortex_ring(self):
        """A displaced ring winds around its circular core and leaves its centre clear."""
        for axis in range(3):
            radial = (axis + 1) % 3
            for radius in (1.0, 2.0):
                with self.subTest(axis=axis + 1, radius=radius):
                    args = (*self.axes, *self.shape, radius, self.center, axis + 1)
                    unit = gpe3d.create_vortex_ring(*args, device=self.device)
                    double = gpe3d.create_vortex_ring(*args, charge=-2, device=self.device)
                    assert_close(double, -2 * unit)
                    self.check_winding(unit, self.indices, radial, axis, 0)
                    for side in (-1, 1):
                        core = self.indices.copy()
                        core[radial] += side * int(2 * radius)
                        self.check_winding(unit, core, radial, axis, side)
                        self.check_winding(double, core, radial, axis, -2 * side)

    def test_vortex_lines(self):
        """Separate line cores have independent windings and no axial variation."""
        for axis in range(3):
            with self.subTest(axis=axis + 1):
                a, b = [i for i in range(3) if i != axis]
                positions = [(0.5, -1.0), (-1.5, 0.5)]
                phase = gpe3d.create_vortex_lines(
                    *self.axes, *self.shape, positions, [1, -1], axis + 1, self.device)
                assert_close(phase, phase.narrow(axis, 0, 1).expand_as(phase))
                for (u, v), q in zip(positions, (1, -1)):
                    core = [n // 2 for n in self.shape]
                    core[a] += int(2 * u)
                    core[b] += int(2 * v)
                    self.check_winding(phase, core, a, b, q)

    def test_vortex_line_count_mismatch(self):
        """Reject unpaired charges or positions so a requested vortex cannot disappear."""
        for counts in ((1, 2), (2, 1)):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                gpe3d.create_vortex_lines(
                    *self.axes, *self.shape, [(0, 0)] * counts[0], [1] * counts[1], 3, self.device)

    def test_invalid_axis(self):
        """Reject invalid ring normals and line directions before creating the phase."""
        args = (*self.axes, *self.shape)
        with self.assertRaises(ValueError):
            gpe3d.create_vortex_ring(*args, 1.0, self.center, 4, device=self.device)
        with self.assertRaises(ValueError):
            gpe3d.create_vortex_lines(*args, [(0, 0)], [1], 0, self.device)


class TestDarkSoliton(unittest.TestCase):
    """Verify the complex mask separately from its action on a condensate."""

    device = "cpu"

    def setUp(self):
        """Use distinct x and z grids with exactly representable core locations."""
        self.shape = (41, 5, 49)
        self.x = torch.arange(-20, 21, dtype=torch.float64, device=self.device) / 4
        self.z = torch.arange(-24, 25, dtype=torch.float64, device=self.device) / 4

    def mask(self, positions, widths, axes, greyness=None):
        """Construct the specified stripes on the common x-z grid."""
        return gpe2d.create_dark_soliton(
            self.x, self.z, *self.shape, positions, widths, axes, greyness, self.device)

    def test_black_soliton(self):
        """The black stripe has a node, a pi phase jump and the prescribed width."""
        for axis, r in ((1, self.x[:, None, None]), (3, self.z[None, None, :])):
            for width in (0.25, 0.75):
                with self.subTest(axis=axis, width=width):
                    mask = self.mask([0.5], [width], [axis])
                    expected = torch.tanh((r - 0.5) / width).expand(self.shape)
                    assert_close(mask, expected.to(torch.cdouble))

    def test_grey_soliton(self):
        """Greyness sets the central density to sin²(alpha) and broadens the dip."""
        alpha = 0.5
        mask = self.mask([-1.0], [0.5], [3], [alpha])
        self.assertAlmostEqual(mask[0, 0, 20].abs().square().item(), math.sin(alpha)**2, places=12)
        c = math.cos(alpha)
        expected = c * torch.tanh(c * (self.z + 1) / 0.5) + 1j * math.sin(alpha)
        assert_close(mask, expected.expand(self.shape))

    def test_multiple_solitons(self):
        """Two separated cores suppress density at both centres and recover between them."""
        mask = self.mask([-2, 2], [0.5, 0.25], [3, 3])
        expected = torch.tanh((self.z + 2) / 0.5) * torch.tanh((self.z - 2) / 0.25)
        assert_close(mask, expected.to(torch.cdouble).expand(self.shape))
        self.assertGreater(mask[0, 0, 24].abs().square().item(), 0.99)

    def test_imprint(self):
        """Imprinting multiplies an existing nonuniform complex field by the mask."""
        x, z = self.x[:, None, None], self.z[None, None, :]
        psi = (2 + x + 1j * z).expand(self.shape).clone()
        mask = self.mask([0.0], [0.5], [3], [0.4])
        expected = psi * mask
        assert_close(gpe2d.imprint_dark_soliton(psi, mask), expected)

    def test_invalid_axis(self):
        """The planar model accepts only x and z stripes."""
        with self.assertRaises(ValueError):
            self.mask([0], [1], [2])


# Run the same analytical checks on each backend, including device and dtype.
requires_cuda = unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")


@requires_cuda
class TestInitGridCUDA(TestInitGrid):
    device = "cuda"


@requires_cuda
class TestModGradPsiCUDA(TestModGradPsi):
    device = "cuda"


@requires_cuda
class TestEvolutionCUDA(TestEvolution):
    device = "cuda"

    def test_cpu_cuda_parity(self):
        """Repeated 3-D split steps preserve the same complex field on both backends."""
        (x, y, z), _, p_sq = spectral_grid(3, "cpu")
        trap = x.square() + y.square() + z.square()
        initial = torch.exp(-trap + 1j * (x - z))
        results = []
        for device in ("cpu", self.device):
            psi = initial.to(device).clone()
            potential = trap.to(device)
            kinetic = p_sq.to(device)
            for _ in range(10):
                psi = gpe.split_step_step(psi, potential, 0.05, kinetic, 0.05)
                self.assertEqual(psi.device, potential.device)
            results.append(psi.cpu())
        assert_close(results[1], results[0], atol=1e-11, rtol=1e-11)


@requires_cuda
class TestObservablesCUDA(TestObservables):
    device = "cuda"


@requires_cuda
class TestVorticesCUDA(TestVortices):
    device = "cuda"


@requires_cuda
class TestDarkSolitonCUDA(TestDarkSoliton):
    device = "cuda"


if __name__ == "__main__":
    unittest.main(verbosity=2)
