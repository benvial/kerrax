"""Failed runs, replayed schedules, option validation and the value contracts."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kerrax as kx
from kerrax import _planner
from kerrax._propagate import _medium
from kerrax._steppers import nonlinear, rk4ip_step, rk4ip_step_fsal

EPS = np.finfo(np.float64).eps
T0 = 100e-15
B2 = -2e-26
G = 0.1
LD = T0**2 / abs(B2)
P1 = abs(B2) / (G * T0**2)
GRID = kx.Grid(256, 40 * T0, 1550e-9)
A0 = kx.sech_pulse(GRID, peak_power=4 * P1, t0=T0)
LENGTH = np.pi / 4 * LD


def wg(gamma=G):
    return kx.Waveguide(
        dispersion=jnp.asarray([B2]), gamma=gamma, shock_time=jnp.asarray(0.0)
    )


FAILING = kx.SolverOptions(rtol=1e-8, max_steps=4, throw=False)
PLAIN = kx.SolverOptions(rtol=1e-8, max_steps=400)


# -- failed runs: the derivative is NaN, never a silent zero -------------------


@pytest.mark.parametrize("both", [False, True])
def test_reverse_gradient_of_a_failed_run_is_nan(both):
    z = jnp.asarray([0.01 * LD, LENGTH])

    def loss(g):
        env = kx.propagate(A0, wg(g), GRID, z=z, options=FAILING).envelope
        return jnp.sum(jnp.abs(env if both else env[-1]) ** 2)

    assert np.isnan(float(loss(G)))
    assert np.isnan(float(jax.grad(loss)(G)))
    assert np.isnan(float(jax.jvp(loss, (G,), (1.0,))[1]))


# -- reverse mode through the planned path -------------------------------------


def test_reverse_gradient_of_the_planned_path_equals_the_frozen_schedule_one():
    plan = kx.propagate(A0, wg(), GRID, z=LENGTH, options=PLAIN)

    def energy(result):
        # the peak power: a window energy nearly cancels in its derivative and
        # would measure the conditioning, not the trace difference
        return jnp.abs(result.envelope[-1, GRID.n_points // 2]) ** 2

    def planned(g):
        return energy(kx.propagate(A0, wg(g), GRID, z=LENGTH, options=PLAIN))

    def frozen(g):
        return energy(
            kx.propagate(
                A0, wg(g), GRID, z=LENGTH, options=PLAIN, schedule=plan.schedule
            )
        )

    # R: the planned derivative replays the same schedule with the same
    # arithmetic, in another trace; only XLA fusion differs: K log2(N) eps with
    # K = 265 steps is 4.7e-13 worst case (measured 8e-15), taken 1e-12.
    gp, gf = float(jax.grad(planned)(G)), float(jax.grad(frozen)(G))
    assert abs(gp - gf) <= 1e-12 * abs(gf)


# -- replaying a schedule ------------------------------------------------------


def test_replaying_the_schedule_of_a_failed_run_is_refused():
    failed = kx.propagate(A0, wg(), GRID, z=LENGTH, options=FAILING)
    assert not bool(failed.success)
    with pytest.raises(ValueError, match="does not cover segment 0"):
        kx.propagate(
            A0, wg(), GRID, z=LENGTH, options=FAILING, schedule=failed.schedule
        )


def test_a_traced_truncated_schedule_is_reported_and_nan():
    failed = kx.propagate(A0, wg(), GRID, z=LENGTH, options=FAILING)
    run = jax.jit(
        lambda sched, opts_throw: kx.propagate(
            A0,
            wg(),
            GRID,
            z=LENGTH,
            options=FAILING.replace(throw=opts_throw),
            schedule=sched,
        ),
        static_argnums=1,
    )
    res = run(failed.schedule, False)
    assert not bool(res.success)
    assert np.all(np.isnan(np.asarray(res.envelope)))
    with pytest.raises(Exception, match="does not cover segment 0"):
        jax.block_until_ready(run(failed.schedule, True).envelope)


def test_a_valid_traced_schedule_succeeds():
    plan = kx.propagate(A0, wg(), GRID, z=LENGTH, options=PLAIN)
    res = jax.jit(
        lambda s: kx.propagate(A0, wg(), GRID, z=LENGTH, options=PLAIN, schedule=s)
    )(plan.schedule)
    assert bool(res.success)
    assert np.all(np.isfinite(np.asarray(res.envelope)))


@pytest.mark.parametrize("edit", ["negative", "above_one"])
def test_fractions_outside_the_unit_interval_are_refused(edit):
    plan = kx.propagate(A0, wg(), GRID, z=LENGTH, options=PLAIN)
    fr = np.asarray(plan.schedule.fractions).copy()
    # two slots swap mass: the sum stays one, the range does not
    fr[0, 0], fr[0, 1] = (
        (-0.5, fr[0, 0] + fr[0, 1] + 0.5)
        if edit == "negative"
        else (
            1.5,
            fr[0, 0] + fr[0, 1] - 1.5,
        )
    )
    with pytest.raises(ValueError, match="does not cover"):
        kx.propagate(
            A0,
            wg(),
            GRID,
            z=LENGTH,
            options=PLAIN,
            schedule=plan.schedule.replace(fractions=fr),
        )


def test_the_gradient_does_not_reach_a_schedule_argument():
    plan = kx.propagate(A0, wg(), GRID, z=LENGTH, options=PLAIN)

    def loss(fractions):
        sched = plan.schedule.replace(fractions=fractions)
        res = kx.propagate(A0, wg(), GRID, z=LENGTH, options=PLAIN, schedule=sched)
        return jnp.abs(res.envelope[-1, GRID.n_points // 2]) ** 2

    grad = jax.grad(loss)(plan.schedule.fractions)
    assert float(jnp.max(jnp.abs(grad))) == 0.0


# -- SolverOptions ---------------------------------------------------------------


def test_integral_float_max_steps_is_cast_and_runs():
    opts = kx.SolverOptions(max_steps=64.0)
    assert opts.max_steps == 64
    assert isinstance(opts.max_steps, int)
    assert kx.propagate(A0, wg(), GRID, z=0.05, options=opts).n_steps > 0


@pytest.mark.parametrize("bad", [64.5, 0, -3])
def test_bad_max_steps_is_a_value_error(bad):
    with pytest.raises(ValueError, match="max_steps"):
        kx.SolverOptions(max_steps=bad)


@pytest.mark.parametrize("bad", [True, "64", None])
def test_non_integer_max_steps_is_a_type_error(bad):
    with pytest.raises(TypeError, match="max_steps"):
        kx.SolverOptions(max_steps=bad)


@pytest.mark.parametrize("bad", ["no", 1, None])
def test_throw_must_be_a_bool(bad):
    with pytest.raises(TypeError, match="throw"):
        kx.SolverOptions(throw=bad)


def test_array_tolerances_become_hashable_floats():
    opts = kx.SolverOptions(rtol=np.array(1e-6), atol=jnp.asarray(0.0))
    assert type(opts.rtol) is float
    assert type(opts.atol) is float
    hash(opts)


# -- failure codes ---------------------------------------------------------------


def test_nan_envelope_is_reported_as_non_finite_not_as_a_budget():
    bad = jnp.full(GRID.n_points, jnp.nan + 0j)
    with pytest.raises(kx.errors.PropagationError, match="not finite"):
        kx.propagate(
            bad,
            wg(),
            GRID,
            z=jnp.asarray([0.0, 0.1]),
            options=kx.SolverOptions(max_steps=16),
        )


def _plan(zs, spectrum0=None):
    medium = _medium(wg(), GRID)
    s0 = jnp.fft.ifft(A0) if spectrum0 is None else spectrum0
    return _planner.plan(
        s0,
        jnp.asarray(zs),
        medium,
        "rk4ip",
        rtol=jnp.asarray(1e-6),
        atol=jnp.asarray(0.0),
        max_steps=16,
    )


@pytest.mark.parametrize("zs", [[0.05, np.nan], [-0.1], [0.05, np.inf]])
def test_a_negative_or_non_finite_position_has_its_own_code(zs):
    plan = _plan(zs)
    assert int(plan.code) == _planner.INVALID_Z
    assert int(plan.segment) == len(zs) - 1


def test_a_decreasing_position_keeps_the_decreasing_code():
    assert int(_plan([0.05, 0.02]).code) == _planner.DECREASING


def test_invalid_traced_z_message():
    run = jax.jit(lambda z: kx.propagate(A0, wg(), GRID, z=z, options=PLAIN).envelope)
    with pytest.raises(Exception, match="negative or not finite"):
        jax.block_until_ready(run(jnp.asarray([0.05, jnp.nan])))


def test_a_later_invalid_position_does_not_spoil_the_earlier_segment():
    plan = _plan([0.05, np.nan])
    assert int(plan.accepted[0]) > 0
    assert bool(jnp.all(jnp.isfinite(plan.snapshots[0])))


# -- first same as last ----------------------------------------------------------


def test_fsal_step_equals_the_plain_step_and_returns_the_new_evaluation():
    medium = _medium(wg(), GRID)
    s0 = jnp.fft.ifft(A0)
    h = LD / 50
    new, est = jax.jit(lambda s: rk4ip_step(s, h, medium, with_error=True))(s0)
    new2, est2, n_new = jax.jit(
        lambda s: rk4ip_step_fsal(s, h, medium, nonlinear(medium)(s))
    )(s0)
    # R: the same operations; XLA fusion only, a few eps log2(N) = 1e-14 relative.
    for a, b in ((new, new2), (est, est2)):
        assert float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b)) < 1e-14
    ref = nonlinear(medium)(new2)
    assert float(jnp.linalg.norm(n_new - ref) / jnp.linalg.norm(ref)) < 1e-14


# -- replace, casting, repr --------------------------------------------------------


def test_replace_on_every_value_type():
    w = wg()
    assert float(w.replace(gamma=0.3).gamma) == 0.3
    tab = kx.Tabulated([1e15, 2e15, 3e15, 4e15], [1.0, 2.0, 3.0, 5.0])
    assert tab.replace(values=jnp.arange(4.0)).values[3] == 3.0
    res = kx.propagate(A0, w, GRID, z=0.05, options=PLAIN)
    assert not bool(res.replace(success=jnp.asarray(False)).success)
    assert res.replace(z=res.z).envelope is res.envelope


def test_raman_fields_are_float64_arrays():
    r = kx.DampedOscillator(fraction=0.2, tau1=12e-15, tau2=32e-15)
    for name in ("fraction", "tau1", "tau2"):
        v = getattr(r, name)
        assert v.dtype == jnp.float64
    s = kx.SampledRaman(
        fraction=0.2, samples=np.ones(256, dtype=np.float32), dt=GRID.dt
    )
    assert s.samples.dtype == jnp.float64
    assert s.fraction.dtype == jnp.float64
    assert kx.LinAgrawal().tau_b.dtype == jnp.float64
    assert kx.HollenbeckCantrell().fraction.dtype == jnp.float64


def test_a_non_scalar_raman_time_is_a_value_error():
    with pytest.raises(ValueError, match="scalar"):
        kx.DampedOscillator(tau1=np.array([1e-14, 2e-14]))


def test_repr_carries_units():
    res = kx.propagate(A0, wg(), GRID, z=0.05, options=PLAIN)
    tab = kx.Tabulated([1e15, 2e15, 3e15, 4e15], [1.0, 2.0, 3.0, 5.0])
    full = kx.Waveguide(
        dispersion=jnp.asarray([B2, 1e-40]),
        gamma=G,
        raman=kx.DampedOscillator(),
        carrier_frequency=GRID.carrier_frequency,
    )
    cases = [
        (wg(), "ps^2/km"),
        (wg(), "1/(W km)"),
        (kx.Waveguide(dispersion=jnp.asarray([B2]), gamma=G), "shock_time=1/omega0"),
        (full, "ps^3/km"),
        (full, "THz"),
        (tab, "THz"),
        (res, "sqrt(W)"),
        (res, " m "),
        (kx.DampedOscillator(), "fs"),
        (kx.LinAgrawal(), "fs"),
        (kx.HollenbeckCantrell(), "fs"),
        (kx.SampledRaman(fraction=0.2, samples=np.ones(256), dt=GRID.dt), "fs"),
    ]
    for obj, unit in cases:
        assert unit in repr(obj), (type(obj).__name__, unit)
    assert "shock_time=" in repr(full)
    assert "fs" in repr(wg(gamma=G).replace(shock_time=jnp.asarray(1e-15)))
