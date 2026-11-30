r"""Newton steady states against published scalings of the Lugiato-Lefever soliton.

The ring is the one of the conftest. Each test names its law, the measured
constant of this implementation, and the tolerance (law, measured, times three).
"""

import math

import numpy as np
import pytest

import kerrax as kx

OPTIONS = kx.SteadyStateOptions(throw=False)


def solve_soliton(ring, grid, pump):
    """The Newton soliton from the sech ansatz of the pump."""
    state = kx.steady_state(
        kx.soliton_ansatz(ring, grid, pump), ring, grid, pump=pump, options=OPTIONS
    )
    assert bool(state.success)
    return state


@pytest.mark.parametrize(("f2", "zeta_start"), [(6.0, 4.0), (12.0, 8.0)])
def test_lv03_continuation_fold_at_the_existence_limit(lle, f2, zeta_start):
    r"""Natural continuation in $\zeta_0$ ends at $\pi^2f^2/8$.

    Each solve starts from the previous state (field, pinning template and
    drift), in steps of 0.01. Law: the soliton on a flat background exists for
    $\zeta_0\le\pi^2f^2/8$ (Herr 2014; model truncation M: $N=64$ modes and the
    finite step). Measured: last converged $\zeta_0$ is 7.40 and 14.80 against
    7.4022 and 14.8044, so $|\Delta|\le0.0044$, under half a step; tolerance
    $3\times0.0044=0.0132$. The soliton at $f^2=12$ must start at
    $\zeta_0=8$: from $\zeta_0=4$ the branch folds back onto the flat state at
    12.02 (measured), a feature of the branch and not of the limit.
    """
    ring, _, _ = lle.make_ring(beta2=-3000e-27)
    grid = ring.grid(64)
    step = 0.01
    state = solve_soliton(ring, grid, lle.pump_of(ring, grid, zeta_start, f2))
    last = zeta_start
    for k in range(1, 1500):
        zeta = zeta_start + k * step
        candidate = kx.steady_state(
            state, ring, grid, pump=lle.pump_of(ring, grid, zeta, f2), options=OPTIONS
        )
        if not bool(candidate.success):
            break
        state, last = candidate, zeta
    assert abs(last - math.pi**2 * f2 / 8) < 3 * 0.0044


def test_lv04_mean_power_of_the_soliton(lle):
    r"""The mean power is $f^2/\zeta_0^2+\tfrac2\pi\sqrt{d_2\zeta_0}$ (one soliton).

    Law: the asymptotic mean power of a single soliton on its background (class
    M, the formula is the large-$\zeta_0$ limit). Measured $-1.33\,\%$ at
    $N=256$, $d_2=0.718$, $\zeta_0=10$, $f^2=12$; tolerance
    $3\times1.33\,\%\approx4\,\%$. The normalised power is
    $\psi=E\sqrt{\gamma L/\alpha_\mathrm{tot}}$.
    """
    ring, theta, kappa = lle.make_ring(beta2=-3000e-27)
    grid = ring.grid(256)
    f2, zeta0 = 12.0, 10.0
    state = solve_soliton(ring, grid, lle.pump_of(ring, grid, zeta0, f2))
    d2 = lle.normalised_dispersion(-3000e-27, kappa)
    mean_power = float(state.intracavity_power) * lle.length / theta
    law = f2 / zeta0**2 + 2 / math.pi * math.sqrt(d2 * zeta0)
    assert abs(mean_power / law - 1) < 3 * 0.0133


def test_lv05_raman_self_frequency_shift(lle):
    r"""$\Omega=-8T_RD_2/(15\kappa D_1^2\tau_s^4)$ (Yi 2016, Eq. (1)), red.

    Silica `DampedOscillator`, shock off, $d_2=0.718$, $f^2=40$, $N=256$.
    $\tau_s$ is fitted from the FWHM of the comb with the background removed
    ($\mathrm{FWHM}=1.7627\,\tau_s$), since the closed-form width is 10 to 40 %
    off at these $\zeta_0$. The centroid is the power-weighted mean mode of the
    soliton without background. Law: the formula is the large-$\zeta_0$ limit
    (class M); measured ratio $0.892,0.948,0.981,1.003$ at $\zeta_0=8,12,16,20$,
    converging as $\zeta_0$ grows. Tested at 16 and 20: $|\mathrm{ratio}-1|\le
    3\times0.019=0.057$.
    """
    raman = kx.DampedOscillator()
    ring, _, kappa = lle.make_ring(beta2=-3000e-27, raman=raman)
    n = 256
    grid = ring.grid(n)
    d2 = lle.normalised_dispersion(-3000e-27, kappa) * kappa  # D_2 in rad/s
    for zeta0 in (16.0, 20.0):
        state = solve_soliton(ring, grid, lle.pump_of(ring, grid, zeta0, 40.0))
        field = np.asarray(state.field)
        peak = int(np.argmax(np.abs(field)))
        background = field[(peak + n // 2) % n]  # half a window from the peak
        soliton = field - background
        power = np.abs(np.fft.ifft(soliton)) ** 2
        mu = np.asarray(state.mode_index)
        omega = float(np.sum(mu * power) / np.sum(power)) * lle.d1
        # FWHM of |E - background|^2 about the peak, half-maximum crossings
        # interpolated linearly
        shape = np.roll(np.abs(soliton) ** 2, n // 2 - peak)
        half = shape.max() / 2
        above = np.where(shape >= half)[0]
        first, last = above[0], above[-1]
        left = first - 1 + (half - shape[first - 1]) / (shape[first] - shape[first - 1])
        right = last + (shape[last] - half) / (shape[last] - shape[last + 1])
        fwhm = (right - left) * lle.round_trip / n
        tau_s = fwhm / 1.762747174  # 2 ln(1 + sqrt 2)
        yi = -8 * float(raman.raman_time) * d2 / (15 * kappa * lle.d1**2 * tau_s**4)
        assert omega < 0  # red
        assert abs(omega / yi - 1) < 3 * 0.019


def test_lv06_dispersive_wave_phase_matching(lle):
    r"""The dispersive wave sits at the root of $D_\mathrm{int}(\mu)+\delta+v D_1\mu=0$.

    $\beta_2=-300$ ps$^2$/km, $D_3=-3D_2/80$, $f^2=20$, $N=512$,
    $\zeta_0=6,10$. The comb lines are at $\omega_p+\mu D_1(1-v)$ ($v$ the
    drift), the resonances at $\omega_0+\mu D_1+D_\mathrm{int}(\mu)$, so the
    linear phase matching with $\delta=\omega_0-\omega_p=\zeta_0\kappa/2$ is the
    root above. Law: linear phase matching of a weak soliton tail (class M).
    Measured peak-to-root distance $0.30$ and $0.37$ modes; tolerance
    $3\times0.37=1.1$ modes. The root of $D_\mathrm{int}=0$ alone is 2.3 and
    3.6 modes from the root with detuning and drift, so the test tells the two
    apart.
    """
    n = 512
    beta2 = -300e-27
    _, _, kappa = lle.make_ring(beta2=beta2)
    d2_si = lle.normalised_dispersion(beta2, kappa) * kappa  # D_2, rad/s
    d3 = -3 * d2_si / 80
    beta3 = -lle.round_trip * d3 / (lle.length * lle.d1**3)
    ring, _, _ = lle.make_ring(beta2=beta2, beta3=beta3)
    grid = ring.grid(n)
    modes = np.linspace(-n / 2, n / 2, 200001)
    d_int = d2_si * modes**2 / 2 + d3 * modes**3 / 6
    side = modes * np.sign(-d3) * np.sign(d2_si) > 5  # the side of the wave
    for zeta0 in (6.0, 10.0):
        state = solve_soliton(ring, grid, lle.pump_of(ring, grid, zeta0, 20.0))
        mu = np.asarray(state.mode_index)
        power = np.asarray(state.mode_power)
        phase = d_int + zeta0 * kappa / 2 + float(state.drift) * lle.d1 * modes
        root = modes[side][np.argmin(np.abs(phase[side]))]
        bare_root = modes[side][np.argmin(np.abs(d_int[side]))]
        wave = (mu * np.sign(root) > 10) & (
            power >= np.maximum(np.roll(power, 1), np.roll(power, -1))
        )
        peak = mu[wave][np.argmax(power[wave])]
        assert abs(peak - root) < 3 * 0.37
        assert abs(peak - bare_root) > 3 * 0.37
