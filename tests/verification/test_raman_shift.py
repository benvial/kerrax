r"""Soliton self-frequency shift against Gordon's integral.

A fundamental soliton $\sqrt{P_0}\,\mathrm{sech}(T/T_0)$ with
$\gamma P_0T_0^2=|\beta_2|$ shifts at the rate

$$\frac{\mathrm d\Omega_c}{\mathrm dz}=-\frac{\gamma f_RE_s\Omega_0^2}{\pi}
\int_0^\infty
\mathrm{Im}\,\tilde H_R(x\Omega_0)\,\frac{x^3}{\sinh^2x}\,\mathrm dx,\qquad
E_s=2P_0T_0,\ \Omega_0=\frac{2}{\pi T_0},$$

which reduces to $-8T_R|\beta_2|/(15T_0^4)$ when $\mathrm{Im}\,\tilde H_R$ is linear in
$\Omega$ over the soliton spectrum. The integral is evaluated by quadrature on
the response's own transfer function, so a mistake in the sign of the transform
or in the normalisation of $\tilde H_R$ would show up as a rate of the wrong
size or sign.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import kerrax as kx

FS = 1e-15
B2 = -2e-26  # -20 ps^2/km
GAMMA = 0.1


def gordon_rate(response, t0):
    r"""$\mathrm d\Omega_c/\mathrm dz$ in rad/s/m by trapezoid quadrature in $x$."""
    omega0 = 2.0 / (np.pi * t0)
    p0 = abs(B2) / (GAMMA * t0**2)
    energy = 2 * p0 * t0
    # A grid whose positive offset frequencies are x_k * Omega0 on a uniform
    # x-spacing: Delta Omega = 2 pi / T_w. The transfer function is then read
    # on the nodes without a second implementation.
    dx, x_max = 0.01, 30.0
    n = 2 * round(x_max / dx)
    grid = kx.Grid(n, 2 * np.pi / (dx * omega0), 1550e-9)
    x = np.arange(n // 2) * dx
    im_h = np.imag(np.asarray(response.transfer_function(grid)))[: n // 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = np.where(x > 0, x**3 / np.sinh(x) ** 2, 0.0)
    # The integrand ~ x^4 near 0 and ~ e^-2x at x_max = 30 (e^-60): the
    # trapezoid rule has no boundary term, its error is far below 1e-6.
    integral = np.sum(im_h * weight) * dx
    return -GAMMA * response.fraction * energy * omega0**2 / np.pi * integral


def measured_rate(response, t0):
    """Slope of the energy-weighted spectral centroid over $z\\in[L_D,4L_D]$."""
    ld = t0**2 / abs(B2)
    p0 = abs(B2) / (GAMMA * t0**2)
    # 60 T0 holds the sech tails (e^-30) and dt = T_w/N = 2.9 fs at 200 fs
    # puts the Nyquist offset (~1e15 rad/s) far beyond the spectrum (~1/T0).
    grid = kx.Grid(2**12, 60 * t0, 1550e-9)
    wg = kx.Waveguide(
        dispersion=jnp.asarray([B2]), gamma=GAMMA, raman=response, shock_time=0.0
    )
    a0 = kx.sech_pulse(grid, peak_power=p0, t0=t0)
    z = np.linspace(0.0, 4 * ld, 41)
    opts = kx.SolverOptions(rtol=1e-8, max_steps=4096)
    res = kx.propagate(a0, wg, grid, z=z, options=opts)
    power = np.abs(np.asarray(res.spectrum)) ** 2
    centroid = power @ grid.offset_omega / power.sum(axis=1)
    sel = z >= ld
    return np.polyfit(z[sel], centroid[sel], 1)[0]


@pytest.mark.parametrize(
    ("response", "t0", "tol"),
    [
        # M: first-order perturbation theory in the Raman term leaves a
        # residual falling as T0^-2. Measured 0.23 % for Blow-Wood at 200 fs
        # and 1.1 % for Lin-Agrawal (whose response has a second, slow
        # component); the tolerances are 1 % and 3.5 % (about 3x).
        (kx.DampedOscillator(), 200 * FS, 0.01),
        (kx.LinAgrawal(), 200 * FS, 0.035),
        (kx.DampedOscillator(), 500 * FS, 0.01),
    ],
    ids=["blow_wood_200fs", "lin_agrawal_200fs", "blow_wood_500fs"],
)
def test_centroid_shift_matches_gordon_integral(response, t0, tol):
    rate = measured_rate(response, t0)
    expected = gordon_rate(response, t0)
    assert rate < 0  # red shift
    assert abs(rate / expected - 1) < tol, (rate, expected, rate / expected - 1)


def test_long_soliton_shift_reaches_the_raman_time_form():
    t0 = 500 * FS
    response = kx.DampedOscillator()
    linear_form = -8 * float(response.raman_time) * abs(B2) / (15 * t0**4)
    # M: the T_R form is the T0 -> infinity limit of the integral; for
    # Blow-Wood at 500 fs they differ by 0.2 % (integral / T_R form = 1.002) and
    # the measured shift by 0.26 %: tolerance 1 %.
    assert abs(measured_rate(response, t0) / linear_form - 1) < 0.01
