r"""Opt-in comparison with gnlse-python on the supercontinuum case of Dudley et al.

Skipped unless ``gnlse`` is importable. It is not a dependency: install it by
hand (the PyPI 2.0.0 release breaks on NumPy 2; use the development version of
https://github.com/WUST-FOG/gnlse-python, commit ``214af17``) and run
``just verify -k gnlse``.

The comparison is code against code, so it is made on gnlse's own grid, which
differs from kerrax's in two ways that this test reproduces:

- gnlse's time axis is ``linspace(-T_w/2, T_w/2, N)``, spacing
  $\Delta t_\mathrm{gp}=T_w/(N-1)$, not periodic. kerrax gets gnlse's initial
  sample vector on a window of $N\Delta t_\mathrm{gp}$.
- gnlse's Raman kernel is sampled on that axis (half a sample off the origin).
  kerrax gets gnlse's discrete transfer function, divided by its value at zero
  so that $\tilde H_R(0)=1$.

With $2^{13}$ points over 12.5 ps the grid has no offset frequency at or below
$-\omega_0$, so the shock factor needs no clipping. Complex spectra differ from
gnlse's by a phase $e^{i\Omega T_0}$; power spectra are compared.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kerrax as kx

gnlse = pytest.importorskip("gnlse")

C0 = 299792458.0
N = 2**13
WINDOW = 12.5e-12
LENGTH = 0.15
# beta_2 .. beta_10 in ps^k/m, the form gnlse takes
BETAS_PS = [
    -11.830e-3,
    8.1038e-5,
    -9.5205e-8,
    2.0737e-10,
    -5.3943e-13,
    1.3486e-15,
    -2.5495e-18,
    3.0524e-21,
    -1.7140e-24,
]


@jax.tree_util.register_dataclass
@dataclass(frozen=True, kw_only=True)
class DiscreteKernel(kx.RamanResponse):
    """A Raman response given by its transfer function, $\\tilde H_R(0)=1$."""

    fraction: float = 0.18
    transfer: jax.Array = None  # ty: ignore[invalid-assignment]

    def transfer_function(self, grid):  # noqa: ARG002 (the grid is gnlse's own)
        return self.transfer

    @property
    def raman_time(self):
        return None

    @property
    def decay_time(self):
        return None


@pytest.fixture(scope="module")
def runs():
    setup = gnlse.GNLSESetup()
    setup.resolution = N
    setup.time_window = WINDOW * 1e12  # ps
    setup.wavelength = 835.0  # nm
    setup.fiber_length = LENGTH
    setup.z_saves = 2
    setup.nonlinearity = 0.11
    setup.raman_model = gnlse.raman_blowwood
    setup.self_steepening = True
    setup.method = "RK45"
    setup.rtol = 1e-10
    setup.atol = 1e-12
    setup.dispersion_model = gnlse.DispersionFiberFromTaylor(0.0, np.array(BETAS_PS))
    setup.pulse_model = gnlse.SechEnvelope(1e4, 50.0)  # peak power, FWHM in fs
    solver = gnlse.GNLSE(setup)
    solution = solver.run()

    a0 = np.asarray(solution.At[0])
    gp_dt = WINDOW / (N - 1)
    grid = kx.Grid(N, N * gp_dt, 835e-9)
    # The carrier of both codes: 2 pi c / lambda_0 with c = 299792458 m/s.
    assert abs(solver.w0 * 1e12 / grid.omega0 - 1) < 1e-12

    raman = np.asarray(solver.RW)  # gnlse's discrete transfer, natural order
    kernel = DiscreteKernel(transfer=jnp.asarray(raman / raman[0]))
    wg = kx.Waveguide(
        dispersion=jnp.asarray([b * 1e-12 ** (k + 2) for k, b in enumerate(BETAS_PS)]),
        gamma=0.11,
        raman=kernel,
        shock_time=1.0 / grid.omega0,
    )
    opts = kx.SolverOptions(rtol=1e-8, max_steps=20000)
    res = kx.propagate(a0, wg, grid, z=LENGTH, options=opts)
    return grid, res.envelope[0], np.asarray(solution.At[-1])


def test_power_spectra_agree_with_gnlse(runs):
    grid, ours, theirs = runs
    s_ours = np.abs(np.fft.ifft(np.asarray(ours))) ** 2
    s_theirs = np.abs(np.fft.ifft(theirs)) ** 2
    # Inferred: both solvers are tight (RK4IP 1e-8, RK45 1e-10), so the
    # difference is the scheme and conventions; 1e-3 relative L2 and 0.1 dB.
    # Re-set to 3x the first measured values once the test has run.
    assert np.linalg.norm(s_ours - s_theirs) / np.linalg.norm(s_theirs) < 1e-3
    width = 2 * np.pi * 1e12  # 1 THz smoothing
    d_omega = 2 * np.pi / grid.time_window
    n = int(np.ceil(4 * width / d_omega))
    k = np.exp(-((np.arange(-n, n + 1) * d_omega / width) ** 2))
    k /= k.sum()

    def smooth(s):
        return np.fft.ifftshift(np.convolve(np.fft.fftshift(s), k, mode="same"))

    a, b = smooth(s_ours), smooth(s_theirs)
    ref = max(a.max(), b.max())
    la = 10 * np.log10(np.maximum(a / ref, 1e-30))
    lb = 10 * np.log10(np.maximum(b / ref, 1e-30))
    sel = np.maximum(la, lb) >= -40.0
    assert np.max(np.abs(np.maximum(la, -40) - np.maximum(lb, -40))[sel]) < 0.1
