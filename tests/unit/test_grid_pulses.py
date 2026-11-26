import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kerrax as kx

EPS = np.finfo(np.float64).eps
T0 = 100e-15
N = 1024
# $40T_0$: the Gaussian tails at the window edge are $e^{-200}$, far below round-off.
GRID = kx.Grid(N, 40 * T0, 1550e-9)
P1 = 2.0


def test_spectrum_round_trip():
    rng = np.random.default_rng(0)
    for n in (N, 255):
        g = kx.Grid(n, 40 * T0, 1550e-9)
        a = rng.normal(size=(3, n)) + 1j * rng.normal(size=(3, n))
        back = np.asarray(g.to_envelope(g.to_spectrum(a)))
        # R: FFT pair error ~ $\varepsilon\log_2N=2.2\times10^{-15}$ relative to the
        # peak, times 5.
        assert np.max(np.abs(back - a)) / np.max(np.abs(a)) < 1e-14


def test_parseval():
    a = np.asarray(kx.sech_pulse(GRID, peak_power=P1, t0=T0, chirp=1.5, delay=0.3 * T0))
    s = np.asarray(GRID.to_spectrum(a))
    df = 1.0 / GRID.time_window
    lhs = np.sum(np.abs(a) ** 2) * GRID.dt
    rhs = np.sum(np.abs(s) ** 2) * df
    # R: two sums of N terms plus an FFT,
    # $\varepsilon\log_2N\cdot5=1.1\times10^{-14}\to10^{-14}$ as planned.
    assert abs(lhs / rhs - 1.0) < 1e-14


def test_tone_peaks_on_the_blue_side_bin():
    delta = 5 * 2 * np.pi / GRID.time_window
    a = np.exp(-1j * delta * GRID.time)
    s = np.asarray(GRID.to_spectrum(a))
    k = int(np.argmax(np.abs(s)))
    # Exact: the tone sits on a bin, so the argmax index and the bin's offset are exact.
    assert k == 5
    assert GRID.offset_omega[k] == pytest.approx(delta, rel=4 * EPS)
    assert GRID.offset_omega[k] > 0


def test_gaussian_spectrum_closed_form():
    a = kx.gaussian_pulse(GRID, peak_power=P1, t0=T0)
    s = np.asarray(GRID.to_spectrum(a))
    exact = (
        math.sqrt(2 * math.pi * P1) * T0 * np.exp(-((GRID.offset_omega * T0) ** 2) / 2)
    )
    # Aliasing and truncation $<e^{-400}$, so round-off only: 1e-12 of the peak.
    assert np.max(np.abs(np.abs(s) - exact)) < 1e-12 * exact.max()


def test_delayed_pulse_spectrum_has_linear_phase():
    # A delay $T_c$ multiplies the spectrum by $e^{i\Omega T_c}$; this is what the
    # centred-grid phase factor in to_spectrum guarantees.
    tc = 7 * GRID.dt
    s0 = np.asarray(GRID.to_spectrum(kx.gaussian_pulse(GRID, peak_power=P1, t0=T0)))
    s1 = np.asarray(
        GRID.to_spectrum(kx.gaussian_pulse(GRID, peak_power=P1, t0=T0, delay=tc))
    )
    # Spectrum is 1e-12 accurate (truncation, round-off); compare to the peak.
    assert (
        np.max(np.abs(s1 - s0 * np.exp(1j * GRID.offset_omega * tc)))
        < 1e-12 * np.abs(s0).max()
    )


@pytest.mark.parametrize("pulse", [kx.sech_pulse, kx.gaussian_pulse])
def test_fwhm_and_t0_agree_and_halve_the_power(pulse):
    # Peak sits at index $N/2$; sample 10 steps away is at $T=10\Delta t$.
    fwhm = 20 * GRID.dt
    a = np.asarray(pulse(GRID, peak_power=P1, fwhm=fwhm))
    assert a.dtype == np.complex128
    i = N // 2
    # Closed form evaluated in a few flops: 1e-14 (a few $\varepsilon$).
    assert abs(abs(a[i + 10]) ** 2 / P1 - 0.5) < 1e-14
    assert abs(abs(a[i]) ** 2 / P1 - 1.0) < 1e-14
    scale = (
        2 * math.log(1 + math.sqrt(2))
        if pulse is kx.sech_pulse
        else 2 * math.sqrt(math.log(2))
    )
    b = np.asarray(pulse(GRID, peak_power=P1, t0=fwhm / scale))
    assert np.max(np.abs(a - b)) < 1e-14 * math.sqrt(P1)


def test_chirp_sign_is_an_up_chirp():
    # Instantaneous frequency $-\mathrm d\varphi/\mathrm dT=CT/T_0^2$: positive $C$,
    # positive offset at $T>0$.
    a = np.asarray(kx.gaussian_pulse(GRID, peak_power=P1, t0=T0, chirp=2.0))
    phi = np.unwrap(np.angle(a))
    i = N // 2
    dphi = (phi[i + 11] - phi[i + 9]) / (2 * GRID.dt)
    expected = 2.0 * GRID.time[i + 10] / T0**2
    # Central difference of a quadratic phase is exact up to round-off.
    assert -dphi == pytest.approx(expected, rel=1e-9)


def test_pulses_need_exactly_one_width():
    for kw in ({}, {"t0": T0, "fwhm": T0}):
        with pytest.raises(ValueError, match="exactly one"):
            kx.sech_pulse(GRID, peak_power=1.0, **kw)
        with pytest.raises(ValueError, match="exactly one"):
            kx.gaussian_pulse(GRID, peak_power=1.0, **kw)


def test_pulse_is_differentiable_in_its_floats():
    def energy(p0, t0):
        a = kx.sech_pulse(GRID, peak_power=p0, t0=t0)
        return jnp.sum(jnp.abs(a) ** 2) * GRID.dt

    g = jax.grad(energy, argnums=(0, 1))(P1, T0)
    # $E=2P_0T_0$ ($\mathrm{sech}^2$ integral), so $\partial E/\partial P_0=2T_0$ and
    # $\partial E/\partial T_0=2P_0$; the
    # rectangle sum is spectrally accurate (1e-12).
    assert float(g[0]) == pytest.approx(2 * T0, rel=1e-12)
    assert float(g[1]) == pytest.approx(2 * P1, rel=1e-12)


def test_soliton_helpers():
    beta2, gamma = -2e-26, 1.3e-3
    p1 = kx.soliton_peak_power(beta2=beta2, gamma=gamma, t0=T0)
    # Closed forms of a few flops: 1e-14 (a few $\varepsilon$).
    assert float(p1) == pytest.approx(abs(beta2) / (gamma * T0**2), rel=1e-14)
    n1 = kx.soliton_order(beta2=beta2, gamma=gamma, peak_power=p1, t0=T0)
    assert float(n1) == pytest.approx(1.0, rel=1e-14)
    p3 = kx.soliton_peak_power(beta2=beta2, gamma=gamma, t0=T0, order=3)
    assert float(p3) == pytest.approx(9 * float(p1), rel=1e-14)
    ld = kx.dispersion_length(beta2=beta2, t0=T0)
    assert float(ld) == pytest.approx(T0**2 / abs(beta2), rel=1e-14)
    lnl = kx.nonlinear_length(gamma=gamma, peak_power=p1)
    assert float(lnl) == pytest.approx(1.0 / (gamma * float(p1)), rel=1e-14)
    assert float(ld / lnl) == pytest.approx(1.0, rel=1e-14)
    z0 = kx.soliton_period(beta2=beta2, t0=T0)
    assert float(z0) == pytest.approx(math.pi / 2 * float(ld), rel=1e-14)
    # A complex gamma enters through its real part (Kerr phase).
    nc = kx.soliton_order(beta2=beta2, gamma=gamma + 0.1j * gamma, peak_power=p1, t0=T0)
    assert float(nc) == pytest.approx(1.0, rel=1e-14)


def test_soliton_peak_power_rejects_normal_dispersion():
    with pytest.raises(ValueError, match="anomalous"):
        kx.soliton_peak_power(beta2=2e-26, gamma=1e-3, t0=T0)


def test_grid_axes():
    g = kx.Grid(8, 8e-12, 1550e-9)
    assert g.dt == pytest.approx(1e-12, rel=4 * EPS)
    np.testing.assert_array_equal(g.time, (np.arange(8) - 4) * g.dt)
    assert g.time[4] == 0.0
    # Natural FFT order: DC first, then positive, then negative; spacing 2 pi / T_w.
    assert g.offset_omega[0] == 0.0
    assert g.offset_omega[1] == pytest.approx(2 * np.pi / 8e-12, rel=4 * EPS)
    assert g.offset_omega[-1] < 0
    assert g.omega0 == pytest.approx(2 * np.pi * g.carrier_frequency, rel=4 * EPS)
    np.testing.assert_allclose(g.omega, g.omega0 + g.offset_omega, rtol=4 * EPS)
    np.testing.assert_allclose(g.frequency, g.omega / (2 * np.pi), rtol=4 * EPS)
    # Blue ($\Omega>0$) is shorter in wavelength.
    assert g.wavelength[1] < g.carrier_wavelength < g.wavelength[-1]
    assert "ps" in repr(g)
    assert "nm" in repr(g)


def test_wavelength_is_nan_where_absolute_frequency_is_not_positive():
    # Dudley-like: the grid reaches 1.83 omega0 on the red side.
    g = kx.Grid(2**14, 12.5e-12, 835e-9)
    assert np.pi / g.dt > g.omega0
    bad = g.omega <= 0
    assert bad.any()
    assert np.isnan(g.wavelength[bad]).all()
    assert np.isfinite(g.wavelength[~bad]).all()


def test_from_frequency_and_replace():
    g = kx.Grid.from_frequency(64, 1e-12, 193.5e12)
    assert g.carrier_frequency == pytest.approx(193.5e12, rel=4 * EPS)
    h = g.replace(n_points=128)
    assert h.n_points == 128
    assert h.carrier_wavelength == g.carrier_wavelength


@pytest.mark.parametrize("lam", [1550.0, 1550e-12, 1e-2, 1e-9])
def test_grid_rejects_wavelength_out_of_range(lam):
    with pytest.raises(ValueError, match="did you mean 1550e-9"):
        kx.Grid(64, 1e-12, lam)


@pytest.mark.parametrize("n", [1, 0, -4, 2.5])
def test_grid_rejects_too_few_points(n):
    with pytest.raises(ValueError, match="n_points"):
        kx.Grid(n, 1e-12, 1550e-9)


def test_grid_rejects_bad_window():
    for tw in (0.0, -1e-12, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="time_window"):
            kx.Grid(64, tw, 1550e-9)


def test_grid_rejects_traced_values():
    with pytest.raises(TypeError, match="static"):
        jax.jit(lambda tw: kx.Grid(64, tw, 1550e-9).dt)(1e-12)
    with pytest.raises(TypeError, match="static"):
        jax.jit(lambda lam: kx.Grid(64, 1e-12, lam).dt)(1550e-9)


def test_grid_is_a_leafless_pytree_that_jits():
    leaves, _ = jax.tree_util.tree_flatten(GRID)
    assert leaves == []
    calls = []

    @jax.jit
    def f(x, g):
        calls.append(1)
        return x * g.n_points

    f(1.0, GRID)
    f(2.0, kx.Grid(N, 40 * T0, 1550e-9))  # equal grid: no retrace
    assert len(calls) == 1
    f(1.0, GRID.replace(n_points=2 * N))
    assert len(calls) == 2
