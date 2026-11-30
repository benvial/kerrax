"""Propagation on given step schedules: closed forms, orders, validation."""

import functools
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kerrax as kx
from kerrax._propagate import _medium
from kerrax._steppers import (
    EMBEDDED_WEIGHTS,
    SOLUTION_WEIGHTS,
    rk4ip_step,
    split_step,
)

EPS = np.finfo(np.float64).eps
T0 = 100e-15
B2 = -2e-26
GAMMA = 0.1
LD = T0**2 / abs(B2)  # 0.5 m
P1 = abs(B2) / (GAMMA * T0**2)  # $N=1$ soliton peak power, 20 W
GRID = kx.Grid(1024, 60 * T0, 1550e-9)  # canonical grid: $\Delta t=5.86$ fs
NO_SHOCK = jnp.asarray(0.0)

DUDLEY = np.array(
    [
        -11.830e-27,
        8.1038e-41,
        -9.5205e-56,
        2.0737e-70,
        -5.3943e-85,
        1.3486e-99,
        -2.5495e-114,
        3.0524e-129,
        -1.7140e-144,
    ]
)


def uniform(n_steps: int, n_segments: int = 1) -> jax.Array:
    """Equal steps filling every segment: fractions of shape (segments, n_steps)."""
    return jnp.full((n_segments, n_steps), 1.0 / n_steps)


@functools.lru_cache
def runner(grid: kx.Grid, method: str, n_segments: int, max_steps: int):
    """A jitted propagate on a given schedule, shared across parametrisations."""
    opts = kx.SolverOptions(method=method, max_steps=max_steps)  # ty: ignore[invalid-argument-type]

    @jax.jit
    def run(envelope, waveguide, z, fractions):
        sched = kx.StepSchedule(
            fractions=fractions,
            accepted=jnp.full((n_segments,), max_steps),
            rejected=jnp.zeros((n_segments,), dtype=int),
            method=method,
        )
        return kx.propagate(
            envelope, waveguide, grid, z=z, options=opts, schedule=sched
        )

    return run


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b))


def satsuma_yajima(xi, tau):
    """The N = 2 soliton in u_xi = (i/2) u_tt + i |u|^2 u."""
    return (
        4
        * (np.cosh(3 * tau) + 3 * np.exp(4j * xi) * np.cosh(tau))
        * np.exp(1j * xi / 2)
        / (np.cosh(4 * tau) + 4 * np.cosh(2 * tau) + 3 * np.cos(4 * xi))
    )


def kerr_waveguide(**kw):
    return kx.Waveguide(
        dispersion=jnp.asarray([B2]),
        gamma=GAMMA,
        shock_time=kw.pop("shock_time", NO_SHOCK),
        **kw,
    )


@pytest.mark.parametrize("method", ["rk4ip", "split_step"])
@pytest.mark.parametrize("chirp", [0.0, -2.0])
def test_dispersion_only_gaussian_matches_closed_form(method, chirp):
    b2 = 2e-26
    wg = kx.Waveguide(dispersion=jnp.asarray([b2]), gamma=0.0, shock_time=NO_SHOCK)
    # The chirped pulse ($C=-2$ compresses, then broadens) still has amplitude
    # 1.8e-6 of its peak at $\pm30T_0$ after $3L_D$, so on the canonical $60T_0$
    # window the periodic grid differs from the infinite-line closed form by
    # 6e-7. A $120T_0$ window on the same dt (2048 points) brings the edge
    # amplitude to $e^{-37}\sim10^{-16}$, below the round-off tolerance.
    grid = kx.Grid(2048, 120 * T0, 1550e-9)
    a0 = kx.gaussian_pulse(grid, peak_power=P1, t0=T0, chirp=chirp)
    z = 3 * LD
    res = runner(grid, method, 1, 100)(a0, wg, z, uniform(100))
    a = (1 + 1j * chirp) / T0**2
    q = 1 - 1j * b2 * z * a
    exact = np.sqrt(P1) * q**-0.5 * np.exp(-a * grid.time**2 / (2 * q))
    # R: measured $\le2.5\times10^{-14}$ at 100 steps with an independent solver, x3 for
    # platform FFT differences; below $K\log_2N\,\varepsilon=2.2\times10^{-13}$.
    assert rel(res.envelope[0], exact) < 1e-13
    # Without nonlinearity the error estimate vanishes, so the planner takes
    # the whole length in one step (a second one only if the first trial were
    # rejected) and is as exact as the fixed schedule.
    plan = kx.propagate(
        a0, wg, grid, z=z, options=kx.SolverOptions(method=method, max_steps=8)
    )
    assert int(plan.n_steps) <= 2
    assert rel(plan.envelope[0], exact) < 1e-13


def test_loss_only_follows_beer_lambert_through_dispersion():
    grid = kx.Grid(2**13, 12.5e-12, 835e-9)
    wg = kx.Waveguide(dispersion=DUDLEY, gamma=0.0, alpha=0.7, shock_time=NO_SHOCK)
    a0 = kx.sech_pulse(grid, peak_power=1e3, t0=28.4e-15)
    z = 1.0
    res = runner(grid, "rk4ip", 1, 10)(a0, wg, z, uniform(10))
    # B: the dispersive phase leaves |A_k| alone and exp(-alpha z/2) is one
    # multiplication per step; the error is the FFT pair noise, below
    # 10 steps $\times\log_2N\,\varepsilon=3\times10^{-14}$ worst case relative to the
    # peak; the
    # planned bound is 1e-14 (typical $\sqrt K$ growth).
    got = np.asarray(res.spectrum[0])
    want = np.abs(np.asarray(grid.to_spectrum(a0))) * np.exp(-0.7 * z / 2)
    assert np.max(np.abs(np.abs(got) - want)) / np.max(want) < 1e-14


def tpa_exact(p0, gamma, alpha, length):
    g_re, g_im = gamma.real, gamma.imag
    leff = (1 - np.exp(-alpha * length)) / alpha
    s = 1 + 2 * g_im * p0 * leff
    return p0 * np.exp(-alpha * length) / s, g_re / (2 * g_im) * np.log(s)


@pytest.mark.parametrize(
    ("method", "n_steps", "bound_power", "bound_phase"),
    [
        # A: RK4IP at rtol 1e-8 has $|\delta P|/P\le2\,\mathrm{rtol}$ and
        # $|\delta\varphi|\le2\,\mathrm{rtol}$
        # (measured 0.5-0.6 rtol and 0.57 rtol); split step at rtol 1e-6 has
        # $\le0.11$ and $\le0.2\,\mathrm{rtol}^{2/3}$ (measured 0.035-0.037 and 0.06).
        ("rk4ip", 64, 2e-8, 2e-8),
        ("split_step", 64, 0.11 * 1e-4, 0.2 * 1e-4),
    ],
)
def test_two_photon_absorption_closed_form(method, n_steps, bound_power, bound_phase):
    gamma = 0.1 + 0.03j
    alpha, length = 0.7, 1.0
    grid = GRID
    a0 = kx.sech_pulse(grid, peak_power=P1, t0=T0)
    p0 = np.abs(np.asarray(a0)) ** 2
    ok = p0 > 1e-6 * p0.max()
    run = runner(grid, method, 1, n_steps)
    for fr in (0.0, 0.18):  # traced: one compile; P must not depend on f_R
        wg = kx.Waveguide(
            dispersion=jnp.zeros(0),
            gamma=gamma,
            alpha=alpha,
            raman=kx.DampedOscillator(fraction=fr),
            shock_time=NO_SHOCK,
        )
        res = run(a0, wg, length, uniform(n_steps))
        p_exact, phi = tpa_exact(p0, gamma, alpha, length)
        p = np.asarray(res.power[0])
        assert np.max(np.abs(p[ok] / p_exact[ok] - 1)) < bound_power
        if fr == 0.0:
            ang = np.angle(np.asarray(res.envelope[0]) / np.asarray(a0)) - phi
            assert np.max(np.abs(ang[ok])) < bound_phase
        # the planner at the tolerance the bounds are stated for
        rtol = 1e-8 if method == "rk4ip" else 1e-6
        opts = kx.SolverOptions(method=method, rtol=rtol, max_steps=n_steps)  # ty: ignore[invalid-argument-type]
        plan = kx.propagate(a0, wg, grid, z=length, options=opts)
        p = np.asarray(plan.power[0])
        assert np.max(np.abs(p[ok] / p_exact[ok] - 1)) < bound_power


@pytest.mark.parametrize(
    ("method", "counts", "lo", "hi"),
    [
        # O: $e_n=Cn^{-p}(1+O(1/n))$; RK4IP is pre-asymptotic below $\sim320$, the
        # bands (measured 3.958 and 2.002) tell $p=4$ from 3 and 5, and 2 from 1 and 3.
        ("rk4ip", (640, 1280), 3.8, 4.2),
        ("split_step", (80, 160), 1.95, 2.05),
    ],
)
def test_fixed_step_order_of_convergence(method, counts, lo, hi):
    tau = GRID.time / T0
    a0 = np.sqrt(P1) * satsuma_yajima(0.0, tau) + 0j
    wg = kerr_waveguide()
    z = np.pi / 2 * LD
    # after $\xi=\pi/2$ the $N=2$ soliton returns to itself up to a phase
    exact = a0 * np.exp(1j * np.pi / 4)
    errs = [
        rel(runner(GRID, method, 1, n)(a0, wg, z, uniform(n)).envelope[0], exact)
        for n in counts
    ]
    slope = np.log2(errs[0] / errs[1])
    assert lo <= slope <= hi, (errs, slope)


def test_snapshots_land_on_z_and_a_leading_zero_returns_the_input():
    tau = GRID.time / T0
    a0 = np.sqrt(P1) * satsuma_yajima(0.0, tau) + 0j
    wg = kerr_waveguide()
    zs = jnp.asarray([0.0, np.pi / 8 * LD, np.pi / 4 * LD])
    frac = jnp.concatenate([jnp.zeros((1, 80)), uniform(80, 2)])
    res = runner(GRID, "rk4ip", 3, 80)(a0, wg, zs, frac)
    # a zero-length segment with no steps is an exact skip: only the FFT round
    # trip of the input remains. R: $\varepsilon\log_2N=2.2\times10^{-15}$, times 5.
    assert rel(res.envelope[0], np.asarray(a0)) < 1e-14
    # Two segments of 80 equal steps over pi/8 L_D each are the same 160
    # equal steps as one segment over pi/4 L_D (up to the op order of the
    # scan nesting). R:
    # $K\log_2N\,\varepsilon=160\cdot10\cdot2.2\times10^{-16}=3.5\times10^{-13}$ worst
    # case.
    single = runner(GRID, "rk4ip", 1, 160)(a0, wg, zs[2], uniform(160))
    assert rel(res.envelope[2], np.asarray(single.envelope[0])) < 3.5e-13
    assert res.z.shape == (3,)
    assert res.envelope.shape == (3, GRID.n_points)


def test_padding_slots_change_nothing():
    wg = kerr_waveguide()
    a0 = kx.sech_pulse(GRID, peak_power=4 * P1, t0=T0)
    z = LD / 4
    base = runner(GRID, "rk4ip", 1, 30)(a0, wg, z, uniform(30)).envelope
    padded_frac = jnp.concatenate([uniform(30), jnp.zeros((1, 50))], axis=1)
    padded = runner(GRID, "rk4ip", 1, 80)(a0, wg, z, padded_frac).envelope
    # R: identical operation sequence, skipped slots are exact identities; only
    # XLA fusion differences remain, far below $K\log_2N\,\varepsilon=3\times10^{-14}$.
    assert rel(padded, np.asarray(base)) < 3e-14


def test_step_error_orders_white_box():
    """Slopes 5, 4, 3 of the step error, the embedded and the doubling estimate."""
    wg = kx.Waveguide(
        dispersion=jnp.asarray([B2]),
        gamma=GAMMA,
        raman=kx.DampedOscillator(),
        shock_time=1 / GRID.omega0,
    )
    med = _medium(wg, GRID)
    a0 = np.sqrt(P1) * satsuma_yajima(0.0, GRID.time / T0) + 0j
    s0 = jnp.fft.ifft(a0)
    h0 = LD / 50

    rk = jax.jit(lambda s, h: rk4ip_step(s, h, med, with_error=True))
    ss = jax.jit(lambda s, h: split_step(s, h, med, with_error=True))

    @jax.jit
    def reference(s, h):
        return jax.lax.fori_loop(0, 64, lambda _, a: rk4ip_step(a, h / 64, med), s)

    errs = {"step": [], "embedded": [], "doubling": []}
    hs = [h0 * 2.0**-i for i in range(4)]
    for h in hs:
        ref = reference(s0, h)
        new, est = rk(s0, h)
        errs["step"].append(float(jnp.linalg.norm(new - ref)))
        errs["embedded"].append(float(jnp.linalg.norm(est)))
        _, dbl = ss(s0, h)
        errs["doubling"].append(float(jnp.linalg.norm(dbl)))
    for key, order in (("step", 5), ("embedded", 4), ("doubling", 3)):
        # O: the least-squares slope of $\log e$ against $\log h$ over three
        # halvings, +-0.3 (measured within 0.1) tells orders 3, 4, 5 apart.
        slope = np.polyfit(np.log(hs), np.log(errs[key]), 1)[0]
        assert abs(slope - order) < 0.3, (key, slope)


def test_embedded_weights_satisfy_the_order_three_conditions_exactly():
    f = Fraction
    # the constants the stepper itself uses, as exact rationals
    bhat = [f(x).limit_denominator(100) for x in EMBEDDED_WEIGHTS]
    c = [f(0), f(1, 2), f(1, 2), f(1), f(1)]
    # stages of the interaction-picture RK4 written as a tableau, the fifth
    # being the evaluation at the new point (the classical weights)
    a = [
        [0, 0, 0, 0, 0],
        [f(1, 2), 0, 0, 0, 0],
        [0, f(1, 2), 0, 0, 0],
        [0, 0, f(1), 0, 0],
        [f(1, 6), f(1, 3), f(1, 3), f(1, 6), 0],
    ]
    assert sum(bhat) == 1
    assert sum(b * ci for b, ci in zip(bhat, c, strict=True)) == f(1, 2)
    assert sum(b * ci**2 for b, ci in zip(bhat, c, strict=True)) == f(1, 3)
    second = sum(bhat[i] * a[i][j] * c[j] for i in range(5) for j in range(5))
    assert second == f(1, 6)
    # the fourth-order weights minus the embedded ones are (0,0,0,1,-1)/10
    b4 = [f(x).limit_denominator(100) for x in SOLUTION_WEIGHTS]
    assert [x - y for x, y in zip(b4, bhat, strict=True)] == [
        0,
        0,
        0,
        f(1, 10),
        -f(1, 10),
    ]


def test_jvp_with_respect_to_length_is_the_right_hand_side():
    wg = kx.Waveguide(
        dispersion=jnp.asarray([B2]), gamma=GAMMA, raman=kx.DampedOscillator()
    )
    grid = kx.Grid(256, 40 * T0, 1550e-9)
    a0 = kx.sech_pulse(grid, peak_power=4 * P1, t0=T0)
    z0 = np.pi / 4 * LD
    run = runner(grid, "rk4ip", 1, 496)
    frac = uniform(496)
    out, dout = jax.jvp(
        lambda length: run(a0, wg, length, frac).envelope[0], (z0,), (1.0,)
    )
    med = _medium(wg, grid)
    from kerrax._steppers import nonlinear

    s = jnp.fft.ifft(out)
    rhs = jnp.fft.fft(med.linear * s + nonlinear(med)(s))
    # A: dA/dL differs from F(A(L)) by the derivative of the global RK4IP
    # error, $Cn^{-4}$ for n uniform steps; measured 1.63e-6 at n = 248 and
    # 1.02e-7 at n = 496 (ratio 16, the law), bound 3x the latter.
    assert rel(dout, np.asarray(rhs)) < 3.1e-7


def test_validation_errors():
    wg = kerr_waveguide()
    a0 = kx.sech_pulse(GRID, peak_power=P1, t0=T0)
    sched = kx.StepSchedule(
        fractions=uniform(4),
        accepted=jnp.asarray([4]),
        rejected=jnp.asarray([0]),
        method="rk4ip",
    )
    opts = kx.SolverOptions(max_steps=4)
    with pytest.raises(ValueError, match="envelope"):
        kx.propagate(a0[:-1], wg, GRID, z=0.1, options=opts, schedule=sched)
    for bad in (-1.0, [0.2, 0.1], [[0.1]], [float("nan")], []):
        with pytest.raises(ValueError, match=r"z must"):
            kx.propagate(a0, wg, GRID, z=bad, options=opts, schedule=sched)
    with pytest.raises(ValueError, match="method"):
        kx.propagate(
            a0,
            wg,
            GRID,
            z=0.1,
            options=opts.replace(method="split_step"),
            schedule=sched,
        )
    with pytest.raises(ValueError, match="shape"):
        kx.propagate(
            a0, wg, GRID, z=0.1, options=opts.replace(max_steps=5), schedule=sched
        )
    with pytest.raises(ValueError, match="shape"):
        kx.propagate(a0, wg, GRID, z=[0.1, 0.2], options=opts, schedule=sched)
    for kw in (
        {"method": "euler"},
        {"rtol": 0.0},
        {"atol": -1.0},
        {"max_steps": 0},
    ):
        with pytest.raises(ValueError):
            kx.SolverOptions(**kw)
    with pytest.raises(ValueError, match="method"):
        kx.StepSchedule(
            fractions=uniform(4),
            accepted=jnp.asarray([4]),
            rejected=jnp.asarray([0]),
            method="euler",
        )
    with pytest.raises(ValueError, match="shape"):
        kx.StepSchedule(
            fractions=uniform(4),
            accepted=jnp.asarray([4, 4]),
            rejected=jnp.asarray([0]),
        )


def test_double_precision_guard():
    wg = kerr_waveguide()
    a0 = kx.sech_pulse(GRID, peak_power=P1, t0=T0)
    sched = kx.StepSchedule(
        fractions=uniform(4),
        accepted=jnp.asarray([4]),
        rejected=jnp.asarray([0]),
    )
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(RuntimeError, match="x64"):
            kx.propagate(
                a0,
                wg,
                GRID,
                z=0.1,
                options=kx.SolverOptions(max_steps=4),
                schedule=sched,
            )
    finally:
        jax.config.update("jax_enable_x64", True)


def test_solver_options_and_schedule_are_hashable_pytrees():
    assert jax.tree_util.tree_leaves(kx.SolverOptions()) == []
    assert hash(kx.SolverOptions(rtol=1e-8)) == hash(kx.SolverOptions(rtol=1e-8))
    sched = kx.StepSchedule(
        fractions=uniform(4), accepted=jnp.asarray([4]), rejected=jnp.asarray([0])
    )
    assert len(jax.tree_util.tree_leaves(sched)) == 3
    # no block option: a schedule never exposes the replay's blocks, so the field set
    # is the five solver fields and a new knob fails here
    assert set(kx.SolverOptions.__dataclass_fields__) == {
        "method",
        "rtol",
        "atol",
        "max_steps",
        "throw",
    }
    assert sched.replace(method="split_step").method == "split_step"


def test_result_properties_and_band():
    tab_w = GRID.omega0 + np.linspace(-1.0, 1.0, 9) * 1.0e14
    disp = kx.Tabulated(tab_w, 1e7 + 1e-9 * (tab_w - GRID.omega0) ** 2 * 0.0)
    loss = kx.Tabulated(tab_w[1:-1], 0.5 + 0 * tab_w[1:-1])
    wg = kx.Waveguide(dispersion=disp, gamma=0.0, alpha=loss, shock_time=NO_SHOCK)
    a0 = kx.gaussian_pulse(GRID, peak_power=P1, t0=T0)
    z = jnp.asarray([0.0, 0.2])
    frac = jnp.concatenate([jnp.zeros((1, 10)), uniform(10)])
    res = runner(GRID, "rk4ip", 2, 10)(a0, wg, z, frac)
    assert res.dispersion_band == (tab_w[1], tab_w[-2])
    om = GRID.omega
    out = (om < tab_w[1]) | (om > tab_w[-2])
    s = np.abs(np.asarray(res.spectrum)) ** 2
    want = s[:, out].sum(-1) / s.sum(-1)
    # R: the same masked sum evaluated with another reduction order.
    assert np.max(np.abs(np.asarray(res.energy_outside_band) - want)) < 1e-14
    np.testing.assert_allclose(res.power, np.abs(np.asarray(res.envelope)) ** 2)
    np.testing.assert_allclose(
        res.energy,
        (np.abs(np.asarray(res.envelope)) ** 2).sum(-1) * GRID.dt,
        rtol=1e-14,
    )
    assert int(res.n_steps) == 20
    # R: linear propagation keeps each |A_k|; the fraction varies in z only by
    # the FFT round trips,
    # $K\log_2N\,\varepsilon=20\cdot10\cdot2.2\times10^{-16}=4\times10^{-14}$, taken
    # 1e-13.
    ratio = np.asarray(res.energy_outside_band)
    assert abs(ratio[1] - ratio[0]) < 1e-13
    assert res.energy_spectral_density.shape == res.spectrum.shape
    plain = runner(GRID, "rk4ip", 2, 10)(a0, kerr_waveguide(), z, frac)
    assert plain.dispersion_band is None
    assert plain.energy_outside_band is None


def _photon_number(envelope, grid):
    om = grid.omega
    s = np.fft.ifft(np.asarray(envelope))
    pos = om > 0
    return np.sum(np.abs(s[pos]) ** 2 / om[pos])


def _energy(envelope):
    return np.sum(np.abs(np.asarray(envelope)) ** 2)


@pytest.mark.parametrize(
    ("method", "n_steps", "bound"),
    [
        # A: RK4IP at 533 steps (what rtol 1e-8 takes) conserves to
        # $\le6\,\mathrm{rtol}$
        # (measured here 2.2e-8 to 3.3e-8); the split step's bound 1e-10 is
        # set by its RK4 nonlinear substep, flat in the step (measured 6.3e-11
        # at 523 steps).
        ("rk4ip", 533, 6e-8),
        ("split_step", 523, 1e-10),
    ],
)
def test_invariants_and_their_negative_controls(method, n_steps, bound):
    a0 = np.sqrt(P1) * satsuma_yajima(0.0, GRID.time / T0) + 0j
    z = np.pi / 2 * LD
    run = runner(GRID, method, 1, n_steps)
    frac = uniform(n_steps)
    raman = kx.DampedOscillator()
    shock = jnp.asarray(1 / GRID.omega0)
    out = {}
    for name, kw in (
        ("kerr", {}),
        ("raman", {"raman": raman}),
        ("shock", {"raman": raman, "shock_time": shock}),
    ):
        wg = kx.Waveguide(
            dispersion=jnp.asarray([B2]),
            gamma=GAMMA,
            **({"shock_time": NO_SHOCK} | kw),
        )
        out[name] = np.asarray(run(a0, wg, z, frac).envelope[0])

    def d_e(a):
        return abs(_energy(a) / _energy(a0) - 1)

    def d_n(a):
        return abs(_photon_number(a, GRID) / _photon_number(a0, GRID) - 1)

    assert d_e(out["kerr"]) < bound
    assert d_e(out["raman"]) < bound  # Raman alone conserves energy
    assert d_n(out["shock"]) < bound  # Raman with steepening conserves photons
    # Negative controls: the other quantity drifts by 1.36e-2 and 1.22e-2
    # (measured), 1e4 above the bound of the invariant and above 100 rtol.
    assert d_n(out["raman"]) > 1e-2
    assert d_e(out["shock"]) > 1e-2


def planned(a0, wg, z, method="rk4ip", rtol=1e-8, *, grid=GRID, max_steps=1024, **kw):
    """Eager adaptive propagate; the jitted core is shared by all callers."""
    opts = kx.SolverOptions(method=method, rtol=rtol, max_steps=max_steps, **kw)  # ty: ignore[invalid-argument-type]
    return kx.propagate(a0, wg, grid, z=z, options=opts)


# A: the global error of RK4IP is linear in rtol (measured 17.6-22.7 rtol
# across $10^{-5}$ to $10^{-10}$, bound 70) and that of the split step goes as
# $\mathrm{rtol}^{2/3}$
# (measured 0.61, bound 1.8).
BOUNDS = {"rk4ip": (1e-8, 70.0, 1.0), "split_step": (1e-6, 1.8, 2 / 3)}


@pytest.mark.parametrize("method", ["rk4ip", "split_step"])
def test_adaptive_fundamental_soliton_keeps_shape(method):
    wg = kerr_waveguide()
    a0 = kx.sech_pulse(GRID, peak_power=P1, t0=T0)
    z = 5 * LD
    exact = np.asarray(a0) * np.exp(1j * z / (2 * LD))
    rtol, coeff, power = BOUNDS[method]
    rtols = (1e-6, 1e-8, 1e-10) if method == "rk4ip" else (rtol,)
    for r in rtols:
        res = planned(a0, wg, z, method, r)
        assert rel(res.envelope[0], exact) <= coeff * r**power, (r, res.n_steps)


@pytest.mark.parametrize("method", ["rk4ip", "split_step"])
def test_adaptive_two_soliton_snapshots_follow_the_exact_solution(method):
    tau = GRID.time / T0
    a0 = np.sqrt(P1) * satsuma_yajima(0.0, tau) + 0j
    xis = np.array([np.pi / 8, np.pi / 4, np.pi / 2])
    rtol, _, power = BOUNDS[method]
    # A: measured 22.3-22.7 rtol (RK4IP, 533 steps) and 0.77-0.79 $\mathrm{rtol}^{2/3}$
    # (split step, 523 steps); the bounds are $70\,\mathrm{rtol}$ and
    # $2.4\,\mathrm{rtol}^{2/3}$
    # (3x the measured), well above the grid floor of 6e-10.
    bound = {"rk4ip": 70.0, "split_step": 2.4}[method] * rtol**power
    opts = kx.SolverOptions(method=method, rtol=rtol, max_steps=1024)  # ty: ignore[invalid-argument-type]
    res = kx.propagate(a0, kerr_waveguide(), GRID, z=xis * LD, options=opts)
    assert bool(res.success)
    for j, xi in enumerate(xis):
        exact = np.sqrt(P1) * satsuma_yajima(xi, tau)
        assert rel(res.envelope[j], exact) <= bound, (xi, method)
    assert int(res.schedule.accepted.sum()) == int(res.n_steps)
    # the schedule keeps one row of max_steps slots per position, whatever the
    # replay's blocks
    assert res.schedule.fractions.shape == (len(xis), opts.max_steps)
    # each segment's fractions sum to one up to round-off (K eps, K = max_steps)
    sums = np.asarray(res.schedule.fractions).sum(axis=1)
    assert np.max(np.abs(sums - 1)) < opts.max_steps * EPS


def test_shock_delays_the_energy_centroid_by_its_first_order_amount():
    s = 0.01
    wg = kerr_waveguide(shock_time=jnp.asarray(s * T0))
    a0 = kx.sech_pulse(GRID, peak_power=P1, t0=T0)
    xi = 5.0
    res = planned(a0, wg, xi * LD, rtol=1e-9)
    p = np.asarray(res.power[0])
    centroid = np.sum(GRID.time * p) / np.sum(p)
    # M: the delay is $\tau\gamma P_0z=sT_0\xi$ to first order in $s$; the first
    # neglected term is $O(s^2)$ (measured $0.25$-$0.31\,s^2$).
    assert abs(centroid / (s * T0 * xi) - 1) <= s**2


@pytest.mark.parametrize("method", ["rk4ip", "split_step"])
def test_jvp_with_respect_to_length_on_a_planned_schedule(method):
    wg = kx.Waveguide(
        dispersion=jnp.asarray([B2]), gamma=GAMMA, raman=kx.DampedOscillator()
    )
    grid = kx.Grid(256, 40 * T0, 1550e-9)
    a0 = kx.sech_pulse(grid, peak_power=4 * P1, t0=T0)
    z0 = np.pi / 4 * LD
    rtol, _, power = BOUNDS[method]
    # A: dA/dL differs from F(A(L)) by the derivative of the global error:
    # measured 39 rtol (RK4IP, 1e-6..1e-10; bound 120) and 0.6 rtol^(2/3)
    # (split step; bound 1.8).
    bound = {"rk4ip": 120.0, "split_step": 1.8}[method] * rtol**power
    opts = kx.SolverOptions(method=method, rtol=rtol, max_steps=512)  # ty: ignore[invalid-argument-type]
    out, dout = jax.jvp(
        lambda length: kx.propagate(a0, wg, grid, z=length, options=opts).envelope[0],
        (z0,),
        (1.0,),
    )
    med = _medium(wg, grid)
    from kerrax._steppers import nonlinear

    s = jnp.fft.ifft(out)
    rhs = jnp.fft.fft(med.linear * s + nonlinear(med)(s))
    assert rel(dout, np.asarray(rhs)) <= bound


def test_jit_vmap_and_retracing_of_the_planned_propagation():
    z = 5 * LD
    powers = P1 * jnp.asarray([0.8, 1.0, 1.2])
    batch = jnp.stack([kx.sech_pulse(GRID, peak_power=p, t0=T0) for p in powers])
    wg = kerr_waveguide()
    rtol, coeff, _ = BOUNDS["rk4ip"]
    opts = kx.SolverOptions(rtol=rtol, max_steps=1024)
    traces = []

    @jax.jit
    def jitted(a, w):
        traces.append(1)
        return kx.propagate(a, w, GRID, z=z, options=opts)

    eager = planned(batch[0], wg, z)
    res = jitted(batch[0], wg)
    # R: the jitted call and the eager one run the same compiled planner and
    # replay; a bound of $K\log_2N\,\varepsilon$ with $K\le4096$ steps and $N=1024$ is
    # 9e-12, taken as 1e-11.
    assert rel(res.envelope, np.asarray(eager.envelope)) < 1e-11
    assert int(res.n_steps) == int(eager.n_steps)
    # a new gamma of the same dtype does not retrace
    wg2 = kx.Waveguide(dispersion=jnp.asarray([B2]), gamma=0.11, shock_time=NO_SHOCK)
    jitted(batch[0], wg2)
    jitted(
        batch[0],
        kx.Waveguide(dispersion=jnp.asarray([B2]), gamma=0.12, shock_time=NO_SHOCK),
    )
    assert len(traces) == 1

    # one shared schedule in a vmap equals the unbatched replay on it
    sched = eager.schedule
    shared = jax.jit(
        jax.vmap(lambda a: kx.propagate(a, wg, GRID, z=z, options=opts, schedule=sched))
    )(batch)
    for i in range(3):
        one = kx.propagate(batch[i], wg, GRID, z=z, options=opts, schedule=sched)
        assert rel(shared.envelope[i], np.asarray(one.envelope)) < 1e-11

    # per-element plans against the unbatched adaptive runs: the plans may
    # differ by an accept flipped by round-off, so the bound is twice that of
    # the closed form (2 x 70 rtol)
    batched = jax.jit(jax.vmap(lambda a: kx.propagate(a, wg, GRID, z=z, options=opts)))(
        batch
    )
    for i in range(3):
        one = planned(batch[i], wg, z)
        assert rel(batched.envelope[i], np.asarray(one.envelope)) <= 2 * coeff * rtol
    assert np.all(np.asarray(batched.success))


def test_budget_exhaustion_paths():
    tau = GRID.time / T0
    a0 = np.sqrt(P1) * satsuma_yajima(0.0, tau) + 0j
    wg = kerr_waveguide()
    # an empty segment, a short one, then one that cannot be done in 8 steps
    zs = jnp.asarray([0.0, 0.01 * LD, np.pi / 2 * LD])
    kw = {"rtol": 1e-8, "max_steps": 8}
    with pytest.raises(kx.PropagationError, match=r"max_steps=8.*segment 2.*Raise"):
        planned(a0, wg, zs, **kw)

    opts = kx.SolverOptions(**kw)  # ty: ignore[invalid-argument-type]
    with pytest.raises(jax.errors.JaxRuntimeError, match="segment 2"):
        jax.jit(lambda a: kx.propagate(a, wg, GRID, z=zs, options=opts).envelope)(a0)

    res = planned(a0, wg, zs, throw=False, **kw)
    assert not bool(res.success)
    env = np.asarray(res.envelope)
    assert np.all(np.isfinite(env[:2]))
    assert np.all(np.isnan(env[2]))
    assert rel(env[0], np.asarray(a0)) < 1e-14


def test_traced_decreasing_positions_fail_like_a_budget():
    a0 = kx.sech_pulse(GRID, peak_power=P1, t0=T0)
    wg = kerr_waveguide()
    opts = kx.SolverOptions(max_steps=8, throw=False)
    res = jax.jit(lambda zs: kx.propagate(a0, wg, GRID, z=zs, options=opts).success)(
        jnp.asarray([0.2, 0.1])
    )
    assert not bool(res)
    with pytest.raises(jax.errors.JaxRuntimeError, match="decreases"):
        jax.jit(lambda zs: kx.propagate(a0, wg, GRID, z=zs).envelope)(
            jnp.asarray([0.2, 0.1])
        )


def test_non_finite_input_is_reported():
    wg = kerr_waveguide()
    bad = jnp.full(GRID.n_points, jnp.nan + 0j)
    with pytest.raises(kx.PropagationError, match=r"not finite|floor"):
        planned(bad, wg, 0.1, max_steps=64)
