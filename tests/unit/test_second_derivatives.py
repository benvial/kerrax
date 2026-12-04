"""Second derivatives through the stepped solvers, planned or on a frozen schedule."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c

import kerrax as kx
from kerrax import _replay
from kerrax._steppers import Medium

T0 = 100e-15
B2 = -2e-26
GAMMA = 0.1
LD = T0**2 / abs(B2)
P1 = abs(B2) / (GAMMA * T0**2)
GRID = kx.Grid(64, 40 * T0, 1550e-9)
WEIGHT = jnp.exp(-((jnp.asarray(GRID.offset_omega) * T0 - 2.0) ** 2))
PULSE = kx.sech_pulse(GRID, peak_power=4 * P1, t0=T0)
LENGTH = np.pi / 8 * LD
RTOL = {"rk4ip": 1e-8, "split_step": 1e-6}
EPS = float(np.finfo(np.float64).eps)


def options(method):
    return kx.SolverOptions(method=method, rtol=RTOL[method], max_steps=200)  # ty: ignore[invalid-argument-type]


def waveguide(s):
    """The waveguide of the scaled parameters ``s = (gamma, beta2) / base``."""
    return kx.Waveguide(
        dispersion=jnp.stack([B2 * s[1]]),
        gamma=GAMMA * s[0],
        raman=kx.DampedOscillator(tau1=12.2e-15, tau2=32e-15, fraction=0.18),
    )


@functools.cache
def frozen(method):
    return kx.propagate(
        PULSE, waveguide(jnp.ones(2)), GRID, z=LENGTH, options=options(method)
    ).schedule


def objective(method, planned):
    # plan eagerly: a schedule first computed inside a trace would leak a tracer
    schedule = None if planned else frozen(method)

    def f(s):
        res = kx.propagate(
            PULSE,
            waveguide(s),
            GRID,
            z=LENGTH,
            options=options(method),
            schedule=schedule,
        )
        return jnp.sum(WEIGHT * res.energy_spectral_density[-1]) / (
            jnp.sum(jnp.abs(PULSE) ** 2) * GRID.dt * GRID.time_window
        )

    return f


def fwd_fwd(f, x):
    return jax.jacfwd(jax.jacfwd(f))(x)


def rev_fwd(f, x):
    return jax.jacrev(jax.jacfwd(f))(x)


def fwd_rev(f, x):
    return jax.jacfwd(jax.grad(f))(x)


def rev_rev(f, x):
    return jax.jacrev(jax.grad(f))(x)


def hvp(f, x):
    """The Hessian assembled from forward-over-reverse products with the basis."""
    return jnp.stack([jax.jvp(jax.grad(f), (x,), (e,))[1] for e in jnp.eye(x.shape[0])])


# The planned path takes its primal from the planner and the frozen one from the
# replay, so the two Hessians agree to round-off only, not bit for bit. Measured
# (relative to the largest Hessian entry, in units of the machine epsilon) for
# forward-over-reverse, reverse-over-reverse, forward-over-forward and
# reverse-over-forward: rk4ip 1.03, 4.14, 2.76, 7.59 (and 0.26 for a Hessian-vector
# product); split step 2.07, 2.07, 1.38, 4.83. The bound is 3 x the largest, 7.59 eps.
ROUND_OFF = 3 * 7.59 * EPS


@pytest.mark.parametrize(
    ("method", "order"),
    [
        ("rk4ip", fwd_rev),
        ("rk4ip", rev_rev),
        ("rk4ip", fwd_fwd),
        ("rk4ip", rev_fwd),
        ("rk4ip", hvp),
        ("split_step", fwd_rev),
        ("split_step", rev_rev),
        ("split_step", fwd_fwd),
        ("split_step", rev_fwd),
    ],
)
def test_planned_hessian_equals_the_frozen_schedule_hessian(method, order):
    x = jnp.ones(2)
    planned = order(objective(method, True), x)
    ref = order(objective(method, False), x)
    scale = float(jnp.max(jnp.abs(ref)))
    assert float(jnp.max(jnp.abs(planned - ref))) <= ROUND_OFF * scale


@pytest.mark.parametrize("method", ["rk4ip", "split_step"])
def test_frozen_hessian_matches_central_differences_of_the_gradient(method):
    f = objective(method, False)
    g = jax.jit(jax.grad(f))
    x, step = jnp.ones(2), 1e-4
    fd = jnp.stack(
        [(g(x + step * e) - g(x - step * e)) / (2 * step) for e in jnp.eye(2)]
    )
    h = fwd_rev(f, x)
    err = float(jnp.max(jnp.abs(fd - h)) / jnp.max(jnp.abs(h)))
    # truncation law c step^2 (the central difference of g) plus round-off
    # eps/step (2.2e-12 at step 1e-4, a model: the measured errors
    # follow the step^2 law to two digits); c = 0.83 measured at step 1e-3 and
    # 1e-4 (error 8.3e-7 and 8.3e-9), bound 3 x the sum.
    assert err <= 3 * (0.83 * step**2 + EPS / step)


# --- evolve ---

F0 = c / 1550e-9
RING_LENGTH = 2 * math.pi * 100e-6
NG = 2.1
ALPHA = 2 * math.pi * F0 / 2e6 * NG / c
THETA = ALPHA * RING_LENGTH
KAPPA = (ALPHA * RING_LENGTH + THETA) / (RING_LENGTH * NG / c)


def ring(gamma):
    wg = kx.Waveguide(
        dispersion=[-1e-26, 0.0],
        gamma=gamma,
        alpha=ALPHA,
        shock_time=0.0,
        carrier_frequency=F0,
    )
    return kx.Resonator(
        waveguide=wg, length=RING_LENGTH, coupling=THETA, group_index=NG
    )


@functools.cache
def evolve_case():
    r0 = ring(1.0)
    grid = r0.grid(32)
    pump = kx.Pump.from_normalised(
        r0, grid, normalised_pump=math.sqrt(4.0), normalised_detuning=3.0
    )
    seed = kx.soliton_ansatz(r0, grid, pump)
    t = jnp.asarray([0.3 / KAPPA])
    plan = kx.evolve(seed, r0, grid, pump=pump, t=t).schedule
    return seed, grid, pump, t, plan


def evolve_objective(planned):
    seed, grid, pump, t, plan = evolve_case()

    def f(s):
        out = kx.evolve(
            seed,
            ring(s[0]),
            grid,
            pump=kx.Pump(power=pump.power * s[1], detuning=pump.detuning),
            t=t,
            schedule=None if planned else plan,
        )
        return jnp.sum(out.comb_power[-1][1:]) / out.pump.power

    return f


@pytest.mark.parametrize("order", [fwd_rev, rev_rev, fwd_fwd, rev_fwd])
def test_planned_evolve_hessian_equals_the_frozen_schedule_hessian(order):
    x = jnp.ones(2)
    planned = order(evolve_objective(True), x)
    ref = order(evolve_objective(False), x)
    scale = float(jnp.max(jnp.abs(ref)))
    # The planner's field and the replay's agree to round-off, and a Hessian
    # evaluates the field at the base point, so the difference is amplified by the
    # ten steps of the evolution. Measured 27.0 eps in forward-over-reverse,
    # reverse-over-reverse and reverse-over-forward, 27.7 eps in
    # forward-over-forward; bound 3 x 27.7.
    assert float(jnp.max(jnp.abs(planned - ref))) <= 3 * 27.7 * EPS * scale


# --- exact zeros ---


@pytest.mark.parametrize("method", ["rk4ip", "split_step"])
def test_hessian_through_a_zero_input_field_is_finite_and_zero(method):
    def f(s):
        res = kx.propagate(
            jnp.zeros(GRID.n_points, complex),
            waveguide(s),
            GRID,
            z=LENGTH,
            options=kx.SolverOptions(method=method, max_steps=8),  # ty: ignore[invalid-argument-type]
        )
        return jnp.sum(res.power[-1]) + jnp.sum(res.energy_spectral_density[-1])

    x = jnp.ones(2)
    for order in (fwd_rev, rev_rev):
        h = order(f, x)
        assert bool(jnp.all(jnp.isfinite(h)))
        assert bool(jnp.all(h == 0))


def line_result(field, schedule):
    # coupling 1/4 and pump power 1 W: the through port sqrt(P) - sqrt(theta) E
    # is exactly zero for the constant field E = 2
    r = kx.Resonator(
        waveguide=kx.Waveguide(dispersion=[0.0], gamma=0.0),
        length=1.0,
        coupling=0.25,
        group_index=1.0,
    )
    return kx.EvolutionResult(
        t=jnp.zeros(1),
        field=field,
        grid=GRID,
        resonator=r,
        pump=kx.Pump(power=1.0, detuning=0.0),
        schedule=schedule,
        success=jnp.asarray(True),
    )


def test_squares_have_a_finite_second_derivative_at_an_exact_zero():
    n = GRID.n_points
    schedule = frozen("rk4ip")  # planned eagerly, outside the traces below
    ones = jnp.ones((1, n), complex)
    spectrum_of_ones = GRID.to_spectrum(ones)

    def propagation(s):
        return kx.PropagationResult(
            z=jnp.zeros(1),
            envelope=s * ones,
            grid=GRID,
            schedule=schedule,
            success=jnp.asarray(True),
        )

    def second(f):
        return float(jax.jacfwd(jax.grad(f))(0.0))

    # Five of the six values are exact in floating point; the spectral density
    # sums the squared FFT of ones over 64 modes and is off by 3.3 eps (relative,
    # measured). One bound for all: 3 x that.
    def close(value, expected):
        assert value == pytest.approx(expected, rel=3 * 3.31 * EPS, abs=0.0)

    # envelope s * 1 at s = 0: d2/ds2 of s^2 sum|v|^2 is 2 sum|v|^2
    close(second(lambda s: jnp.sum(propagation(s).power)), 2 * n)
    close(
        second(lambda s: jnp.sum(propagation(s).energy_spectral_density)),
        2 * float(jnp.sum(jnp.abs(spectrum_of_ones) ** 2)),
    )
    # intracavity field s * 1: ifft is s e_0, so the line power sums to s^2
    close(second(lambda s: jnp.sum(line_result(s * ones, schedule).mode_power)), 2)
    close(second(lambda s: line_result(s * ones, schedule).intracavity_power[0]), 2)
    # field 2 - s: the through port is s / 2, exactly zero at s = 0, so the
    # comb power sums to s^2 / 4 and the transmission is s^2 / 4 (P = 1 W)
    close(
        second(lambda s: jnp.sum(line_result((2 - s) * ones, schedule).comb_power)),
        0.5,
    )
    close(second(lambda s: line_result((2 - s) * ones, schedule).transmission[0]), 0.5)


def test_replay_with_no_segment_is_empty():
    n = GRID.n_points
    medium = Medium(
        linear=jnp.zeros(n, dtype=jnp.complex128),
        gamma=jnp.asarray(0.1, dtype=jnp.complex128),
        fraction=None,
        raman_transfer=None,
        tau_shock=jnp.asarray(0.0),
        offset_omega=jnp.zeros(n),
    )
    out = _replay.replay(
        jnp.zeros(n, complex), jnp.zeros((0,)), jnp.zeros((0, 4)), medium, "rk4ip"
    )
    assert out.shape == (0, GRID.n_points)
    assert out.dtype == jnp.complex128


# --- homogeneous_state ---

ORDERS = {
    "ff": (jax.jacfwd, jax.jacfwd),
    "fr": (jax.jacfwd, jax.jacrev),
    "rf": (jax.jacrev, jax.jacfwd),
    "rr": (jax.jacrev, jax.jacrev),
}


FLAT_C = {"lower": 78.9, "upper": 8.76}


def flat_power(branch):
    """:math:`|E|^2` of the flat state in the scaled pump power and detuning."""
    r = ring(1.0)
    _, grid, pump, _, _ = evolve_case()

    def f(s):
        p = kx.Pump(power=pump.power * s[0], detuning=pump.detuning * s[1])
        return jnp.abs(kx.homogeneous_state(r, grid, p, branch=branch)[0]) ** 2

    return f


@pytest.mark.parametrize("branch", ["lower", "upper"])
@pytest.mark.parametrize("mode", list(ORDERS))
def test_flat_state_hessian_matches_central_differences_of_its_gradient(branch, mode):
    f = flat_power(branch)
    outer, inner = ORDERS[mode]
    x, step = jnp.ones(2), 1e-4
    g = jax.jit(jax.grad(f))
    fd = jnp.stack(
        [(g(x + step * e) - g(x - step * e)) / (2 * step) for e in jnp.eye(2)]
    )
    h = jax.jit(outer(inner(f)))(x)
    err = float(jnp.max(jnp.abs(fd - h)) / jnp.max(jnp.abs(h)))
    # truncation law c step^2 plus round-off eps/step. The lower and upper roots
    # differ (|E|^2 = 2.5 and 14.5 W), so the pump is inside the bistable range.
    # c is measured at steps 1e-2, 1e-3, 1e-4 (errors 7.96e-3, 7.89e-5, 7.89e-7
    # lower; 8.76e-4, 8.75e-6, 8.75e-8 upper), the same in all four orders; the
    # round-off part is far below it. Bound 3 x the sum.
    assert err <= 3 * (FLAT_C[branch] * step**2 + EPS / step)


SEEDED_C = 78.7


def seeded_evolve():
    """Intracavity power after an evolution seeded by the flat state of the pump."""
    # built eagerly: a grid cannot be built inside the traces of the derivatives
    seed, grid, pump, t, plan = evolve_case()
    r = ring(1.0)

    def f(s):
        p = kx.Pump(power=pump.power * s[0], detuning=pump.detuning * s[1])
        # a fixed ripple on the flat state, so the evolution is not stationary
        start = kx.homogeneous_state(r, grid, p, branch="lower") + 0.05 * seed
        out = kx.evolve(start, r, grid, pump=p, t=t, schedule=plan)
        return out.intracavity_power[-1]

    return f


@pytest.mark.parametrize("order", [fwd_rev, rev_rev])
def test_evolve_seeded_by_the_flat_state_matches_central_differences(order):
    f = seeded_evolve()
    x, step = jnp.ones(2), 1e-4
    g = jax.jit(jax.grad(f))
    fd = jnp.stack(
        [(g(x + step * e) - g(x - step * e)) / (2 * step) for e in jnp.eye(2)]
    )
    h = order(f, x)
    err = float(jnp.max(jnp.abs(fd - h)) / jnp.max(jnp.abs(h)))
    # truncation law c step^2 plus round-off eps/step; c measured at steps 1e-2,
    # 1e-3, 1e-4 (errors 7.94e-3, 7.86e-5, 7.86e-7), the same in both orders and
    # that of the lower flat state it is seeded by. Bound 3 x the sum.
    assert err <= 3 * (SEEDED_C * step**2 + EPS / step)


# --- failed plans ---


def quartic(a):
    return jnp.sum(jnp.abs(a) ** 4)


def losses(a):
    """A loss quartic in the field and two linear ones.

    The second derivative of a linear loss only sees that of the field.
    """
    middle = a[a.shape[0] // 2]
    return jnp.stack([quartic(a), jnp.real(middle), jnp.imag(middle)])


def failing_run(solver, max_steps):
    """``run(s, schedule)`` with a budget too small for the second snapshot."""
    opts = kx.SolverOptions(rtol=1e-10, max_steps=max_steps, throw=False)
    if solver == "propagate":
        z = jnp.asarray([0.01 * LD, LD])

        def run(s, schedule=None):
            res = kx.propagate(
                PULSE, waveguide(s), GRID, z=z, options=opts, schedule=schedule
            )
            return res.envelope, res.schedule

    else:
        seed, grid, pump, _, _ = evolve_case()
        t = jnp.asarray([0.01 / KAPPA, 3.0 / KAPPA])

        def run(s, schedule=None):
            p = kx.Pump(power=pump.power * s[1], detuning=pump.detuning)
            res = kx.evolve(
                seed, ring(s[0]), grid, pump=p, t=t, options=opts, schedule=schedule
            )
            return res.field, res.schedule

    return run


def all_derivatives(f, x):
    """Both first derivatives and the four orders of the second.

    The first derivatives are the auxiliary output of the second ones, which
    spares their own compilation.
    """
    out = {}
    for name, (outer, inner) in ORDERS.items():

        def first(p, inner=inner):
            d = inner(f)(p)
            return d, d

        # the second letter of the order is its inner mode
        out[name], out[name[1]] = outer(first, has_aux=True)(x)
    return out


def not_all_nan(derivatives):
    return [k for k, v in derivatives.items() if not np.all(np.isnan(np.asarray(v)))]


@pytest.mark.parametrize("replayed", [False, True], ids=["planned", "schedule"])
@pytest.mark.parametrize("solver", ["propagate", "evolve"])
def test_every_derivative_of_a_run_without_an_accepted_step_is_nan(solver, replayed):
    run = failing_run(solver, max_steps=1)
    x = jnp.ones(2)
    field, schedule = run(x)
    assert bool(jnp.all(jnp.isnan(field)))
    assert int(jnp.sum(schedule.accepted)) == 0
    assert bool(jnp.all(schedule.fractions == 0))

    # the schedule is an argument of the jitted function: a concrete truncated
    # one is refused
    @jax.jit
    def derivatives(x, schedule):
        given = schedule if replayed else None
        return all_derivatives(lambda s: losses(run(s, given)[0][-1]), x)

    assert not_all_nan(derivatives(x, schedule)) == []


@pytest.mark.parametrize("solver", ["propagate", "evolve"])
def test_forward_derivative_of_a_snapshot_before_the_failure_is_finite(solver):
    run = failing_run(solver, max_steps=8)
    x = jnp.ones(2)
    field, schedule = run(x)
    assert bool(jnp.all(jnp.isfinite(field[0])))
    assert bool(jnp.all(jnp.isnan(field[1])))

    @jax.jit
    def forward(x, schedule):
        return (
            jax.jacfwd(lambda s: quartic(run(s)[0][0]))(x),
            jax.jacfwd(lambda s: quartic(run(s, schedule)[0][0]))(x),
        )

    for tangent in forward(x, schedule):
        assert bool(jnp.all(jnp.isfinite(tangent)))
        assert bool(jnp.all(tangent != 0))
