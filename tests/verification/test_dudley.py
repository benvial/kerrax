r"""The supercontinuum case of Dudley, Genty and Coen (Rev. Mod. Phys. 2006, Fig. 3).

A 50 fs sech pulse ($T_0=28.4$ fs, $P_0=10$ kW) at 835 nm in a photonic crystal
fibre ($\gamma=0.11$ /W/m, $\beta_2\dots\beta_{10}$ of the paper, Blow-Wood
Raman, $f_R=0.18$, self-steepening) on $2^{14}$ points over 12.5 ps. The
reference is kerrax's own RK4IP at a tight tolerance; the other checks are the
photon number, spectral edges set by an independent implementation, the
dispersive wave at its phase-matched wavelength, and the absence of content at
non-physical frequencies. A last test takes the gradient of a band energy.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kerrax as kx

C0 = 299792458.0
# beta_2 .. beta_10 in ps^k/m (Dudley et al. 2006), converted to s^k/m.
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
BETAS = np.array([b * 1e-12 ** (k + 2) for k, b in enumerate(BETAS_PS)])
T0 = 28.4e-15
P0 = 1e4
LENGTH = 0.15
SNAPSHOTS = np.array([0.05, 0.10, 0.15])
OMEGA0 = 2 * np.pi * C0 / 835e-9


def waveguide(**kw):
    return kx.Waveguide(
        dispersion=jnp.asarray(BETAS),
        gamma=0.11,
        raman=kx.DampedOscillator(),
        shock_time=1.0 / OMEGA0,
        **kw,
    )


def spectrum(field):
    """Power spectrum per bin $|{\\rm ifft}(A)|^2$ in natural FFT order."""
    return np.abs(np.fft.ifft(np.asarray(field))) ** 2


def photon_number(grid, field):
    r"""$\sum_{\omega_k>0}|\tilde A_k|^2/\omega_k$ (non-physical bins excluded)."""
    w = OMEGA0 + grid.offset_omega
    keep = w > 0
    return np.sum(spectrum(field)[keep] / w[keep])


def smooth(values, grid, width):
    """Gaussian smoothing with 1/e half width ``width`` (rad/s), natural order."""
    d_omega = 2 * np.pi / grid.time_window
    n = int(np.ceil(4 * width / d_omega))
    kernel = np.exp(-((np.arange(-n, n + 1) * d_omega / width) ** 2))
    kernel /= kernel.sum()
    shifted = np.fft.fftshift(values)  # ascending frequency
    return np.fft.ifftshift(np.convolve(shifted, kernel, mode="same"))


def smoothed_db_difference(grid, field_a, field_b, floor_db=-40.0, smooth_thz=1.0):
    """Largest dB difference of two smoothed spectra above the floor."""
    width = 2 * np.pi * smooth_thz * 1e12
    sa = smooth(spectrum(field_a), grid, width)
    sb = smooth(spectrum(field_b), grid, width)
    ref = max(sa.max(), sb.max())
    la = 10 * np.log10(np.maximum(sa / ref, 1e-30))
    lb = 10 * np.log10(np.maximum(sb / ref, 1e-30))
    sel = np.maximum(la, lb) >= floor_db
    return float(
        np.max(np.abs(np.maximum(la, floor_db) - np.maximum(lb, floor_db))[sel])
    )


def edges_nm(grid, field, level_db=-30.0):
    """Shortest and longest wavelength (nm) at or above ``level_db`` of the peak."""
    s = spectrum(field)
    w = OMEGA0 + grid.offset_omega
    keep = (w > 0) & (10 * np.log10(np.maximum(s, 1e-300) / s.max()) >= level_db)
    lam = 2 * np.pi * C0 / w[keep] * 1e9
    return lam.min(), lam.max()


# --- V4: the 2^14 reference and what must agree with it ---------------------

GRID = kx.Grid(2**14, 12.5e-12, 835e-9)
A0 = kx.sech_pulse(GRID, peak_power=P0, t0=T0)
# slots per segment: an upper bound on the accepted steps, not a cost
MAX_STEPS = 20000


def run(method, rtol, z):
    opts = kx.SolverOptions(method=method, rtol=rtol, max_steps=MAX_STEPS)  # ty: ignore[invalid-argument-type]
    return kx.propagate(A0, waveguide(), GRID, z=z, options=opts)


@pytest.fixture(scope="module")
def reference():
    """RK4IP at rtol 1e-8 to 5, 10 and 15 cm."""
    return run("rk4ip", 1e-8, SNAPSHOTS)


@pytest.fixture(scope="module")
def rk4ip_loose():
    return run("rk4ip", 1e-7, SNAPSHOTS)


@pytest.fixture(scope="module")
def split_step_loose():
    return run("split_step", 1e-5, SNAPSHOTS[:1])


def rel2(a, b):
    """Relative L2 distance of the power spectra of two fields.

    The spectra, not the fields: the field difference (1.4e-3 measured at
    rtol 1e-7) carries the accumulated phases and delays of the solitons, which
    the power spectrum does not see and a supercontinuum user does not read.
    """
    sa, sb = spectrum(a), spectrum(b)
    return float(np.linalg.norm(sa - sb) / np.linalg.norm(sb))


def test_rk4ip_at_loose_tolerance_agrees_with_reference(reference, rk4ip_loose):
    ref = np.asarray(reference.envelope[-1])
    got = np.asarray(rk4ip_loose.envelope[-1])
    # Measured 2.9e-4 relative L2 of the power spectra; tolerance 1e-3 (~3x).
    assert rel2(got, ref) < 1e-3
    # Measured 0.0083 dB; tolerance 0.03 dB (~3x), in the -40 dB window, on
    # spectra smoothed over 1 THz (the speckle of the raw spectrum is not
    # reproducible at this tolerance).
    assert smoothed_db_difference(GRID, got, ref) < 0.03


def test_split_step_at_loose_tolerance_agrees_with_reference(
    reference, split_step_loose
):
    ref = np.asarray(reference.envelope[0])
    got = np.asarray(split_step_loose.envelope[0])
    # A: error ~ rtol^(2/3). 1.7e-4 was measured at rtol 1e-6 on 2^13 points;
    # at 1e-5 that grows by 10^(2/3) = 4.6, and a factor 3 of margin gives
    # 2.5e-3.
    assert rel2(got, ref) < 2.5e-3


def test_photon_number_is_conserved_at_every_snapshot(reference, rk4ip_loose):
    n0 = photon_number(GRID, A0)
    for res, rtol in ((reference, 1e-8), (rk4ip_loose, 1e-7)):
        for field in res.envelope:
            # A: |dN/N| <= 150 rtol (measured 16-47 rtol), with shock and
            # Raman on: the photon number, not the energy, is the invariant.
            assert abs(photon_number(GRID, field) / n0 - 1) < 150 * rtol


@pytest.mark.parametrize(
    ("index", "blue", "red"),
    [(0, 523.0, 1202.7), (2, 496.7, 1286.5)],
    ids=["5cm", "15cm"],
)
def test_minus_30_db_edges_match_an_independent_implementation(
    reference, index, blue, red
):
    got_blue, got_red = edges_nm(GRID, reference.envelope[index])
    # M: values from an independent implementation, identical within 0.1 nm
    # across tolerances, grids ($2^{14}$ and $2^{15}$) and shock clipping.
    # The band 2 nm is about 8 bins at 500 nm and 4.5 bins at 1290 nm.
    assert abs(got_blue - blue) < 2.0, got_blue
    assert abs(got_red - red) < 2.0, got_red


def test_dispersive_wave_sits_in_the_phase_matched_band(reference):
    s = spectrum(reference.envelope[-1])
    lam = 2 * np.pi * C0 / (OMEGA0 + GRID.offset_omega) * 1e9
    window = (lam > 550) & (lam < 750)
    peak = lam[window][np.argmax(s[window])]
    # Phase matching beta(w) - beta(ws) - beta1(ws)(w - ws) = gamma Ps / 2 of
    # a soliton at 835 nm: 613-684 nm for soliton peak powers from 38 kW down
    # to 0.
    assert 613.0 < peak < 684.0, peak


def test_nothing_grows_at_non_physical_frequencies(reference):
    s = spectrum(reference.envelope[-1])
    below_zero = (OMEGA0 + GRID.offset_omega) <= 0
    assert below_zero.any()  # the grid reaches omega <= 0 (Nyquist 4.1e15 > 2.3e15)
    level = 10 * np.log10(s[below_zero].max() / s.max())
    # R: the shock factor is clipped at zero there, so only round-off (about
    # -264 dB, measured -279 dB) feeds those bins. -200 dB leaves 60 dB margin
    # and an unclipped factor (-48.6 dB measured) fails by 150 dB.
    assert level < -200.0, level


# --- V5: gradient of a band energy through the fission ----------------------

GRID5 = kx.Grid(2**13, 12.5e-12, 835e-9)
A5 = kx.sech_pulse(GRID5, peak_power=P0, t0=T0)
LAM5 = 2 * np.pi * C0 / (OMEGA0 + GRID5.offset_omega)
BAND5 = jnp.asarray((LAM5 > 450e-9) & (LAM5 < 600e-9), dtype=float)
LENGTH5 = 0.05
STEPS5 = 2048


def waveguide5(x):
    return kx.Waveguide(
        dispersion=jnp.concatenate(
            [jnp.stack([x["beta2"], x["beta3"]]), jnp.asarray(BETAS[2:])]
        ),
        gamma=x["gamma"],
        alpha=x["alpha"],
        raman=kx.DampedOscillator(),
        shock_time=1.0 / OMEGA0,
    )


X5 = {
    "gamma": jnp.asarray(0.11),
    "beta2": jnp.asarray(BETAS[0]),
    "beta3": jnp.asarray(BETAS[1]),
    "alpha": jnp.asarray(0.0),
    "envelope": A5,
    "length": jnp.asarray(LENGTH5),
}


@pytest.fixture(scope="module")
def frozen5():
    """The step schedule of RK4IP at rtol 1e-6 at the base point."""
    opts = kx.SolverOptions(rtol=1e-6, max_steps=STEPS5)
    plan = kx.propagate(A5, waveguide5(X5), GRID5, z=LENGTH5, options=opts)
    return plan.schedule


def objective5(x, schedule):
    opts = kx.SolverOptions(rtol=1e-6, max_steps=STEPS5)
    res = kx.propagate(
        x["envelope"],
        waveguide5(x),
        GRID5,
        z=x["length"],
        options=opts,
        schedule=schedule,
    )
    s = jnp.abs(jnp.fft.ifft(res.envelope[0])) ** 2
    return jnp.sum(BAND5 * s) / jnp.sum(s)


def test_taylor_remainder_of_band_energy_has_slope_two(frozen5):
    # One random joint direction over every leaf; each component is scaled by a
    # physical size so a single epsilon moves all leaves by a similar relative
    # amount (alpha = 0 is scaled by 1/L).
    rng = np.random.default_rng(1)
    window = np.exp(-((GRID5.time / (3 * T0)) ** 2))
    v_env = jnp.asarray(
        (rng.standard_normal(GRID5.n_points) + 1j * rng.standard_normal(GRID5.n_points))
        * window
    )
    scales = {
        "gamma": 0.11,
        "beta2": abs(BETAS[0]),
        "beta3": abs(BETAS[1]),
        "alpha": 1.0 / LENGTH5,
        "envelope": float(jnp.linalg.norm(A5) / jnp.linalg.norm(v_env)),
        "length": LENGTH5,
    }
    signs = rng.choice([-1.0, 1.0], size=6)
    direction = {
        name: jnp.asarray(sign * scales[name])
        for name, sign in zip(X5, signs, strict=True)
    }
    direction["envelope"] = v_env * scales["envelope"] * signs[4]

    j = jax.jit(lambda x: objective5(x, frozen5))
    g = jax.jit(jax.grad(lambda x: objective5(x, frozen5)))(X5)
    # Directional derivative of a real function: Re(g v) leaf by leaf (for a
    # complex leaf jax.grad returns the conjugate cotangent).
    dot = sum(float(jnp.sum(jnp.real(g[k] * direction[k]))) for k in X5)
    j0 = float(j(X5))
    # eps_i = 6e-5 * 2^-i: below 1e-3 / 16, where every leaf is asymptotic
    # (the length is pre-asymptotic above, with slopes 1.57, 0.0, 1.37).
    eps = 6e-5 * 2.0 ** -np.arange(5)
    r = []
    for e in eps:
        x = jax.tree_util.tree_map(lambda a, d, e=e: a + e * d, X5, direction)
        r.append(abs(float(j(x)) - j0 - e * dot))
    slopes = np.log2(np.array(r[:-1]) / np.array(r[1:]))
    # T: J(x + e v) = J + e <g, v> + O(e^2) gives slope 2 with the exact gradient
    # and 1 with a wrong one; measured 1.979-2.003 per leaf on this range. The
    # round-off floor of r (about 1e-16 J / e^2 relative) is far below r_4.
    assert np.all((slopes > 1.9) & (slopes < 2.1)), slopes
