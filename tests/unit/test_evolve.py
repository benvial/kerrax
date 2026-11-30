"""Slow-time evolution of the LLE: ``evolve``, its result and its gradients."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c

import kerrax as kx
from kerrax import _replay
from kerrax.errors import PropagationError

EPS = np.finfo(np.float64).eps
LAMBDA0 = 1550e-9
F0 = c / LAMBDA0
W0 = 2 * math.pi * F0
NG = 2.1
LENGTH = 2 * math.pi * 100e-6
QI = 2e6
ALPHA = W0 / QI * NG / c  # intrinsic power attenuation, 1/m
THETA = ALPHA * LENGTH  # critical coupling
T_R = LENGTH * NG / c
D1 = 2 * math.pi / T_R
A_TOT = (ALPHA * LENGTH + THETA) / 2
KAPPA = 2 * A_TOT / T_R
LIFETIME = 1 / KAPPA  # photon lifetime, s


def beta2_of(d2):
    """The $\\beta_2$ giving the normalised dispersion $d_2=D_2/\\kappa$."""
    return -2 * A_TOT * d2 / (LENGTH * D1**2)


def ring(d2=0.2, *, beta3=0.0, raman=False, gamma=1.0):
    wg = kx.Waveguide(
        dispersion=[beta2_of(d2), beta3],
        gamma=gamma,
        alpha=ALPHA,
        raman=kx.DampedOscillator() if raman else None,
        shock_time=0.0,
        carrier_frequency=F0,
    )
    return kx.Resonator(waveguide=wg, length=LENGTH, coupling=THETA, group_index=NG)


def pump_of(resonator, grid, zeta0, f2):
    return kx.Pump.from_normalised(
        resonator, grid, normalised_pump=math.sqrt(f2), normalised_detuning=zeta0
    )


def uniform_schedule(k, slots):
    """``k`` equal steps in one segment, zero-padded to ``slots`` (one compile)."""
    fractions = jnp.zeros((1, slots)).at[0, :k].set(1.0 / k)
    return kx.StepSchedule(
        fractions=fractions, accepted=jnp.asarray([k]), rejected=jnp.asarray([0])
    )


def comb_relative(result, reference):
    """Relative l2 distance of the comb powers of the last snapshot."""
    a, b = result.comb_power[-1], reference.comb_power
    return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


def field_relative(field, reference):
    """Relative l2 distance of two fields through their spectra."""
    a, b = jnp.fft.ifft(field), jnp.fft.ifft(reference)
    return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


# --- the cold cavity (L6, evolve part) and the result's line observables ---


@pytest.fixture(scope="module")
def cold():
    r = ring(d2=0.2, gamma=0.0)
    grid = r.grid(16)
    return r, grid


def test_l06_cold_cavity_transmission(cold):
    r, grid = cold
    # the adaptive planner with default options: the drive quadrature error
    # enters the step control, so a cold cavity is resolved too
    lifetimes = 10
    rtol = kx.SolverOptions().rtol

    @jax.jit  # one compile for the three detunings
    def run(pump):
        return kx.evolve(
            jnp.zeros(16, complex),
            r,
            grid,
            pump=pump,
            t=jnp.asarray([lifetimes * LIFETIME]),
        )

    for zeta0 in (-2.0, 0.0, 3.0):
        pump = pump_of(r, grid, zeta0, 1.0).replace(power=1e-3)
        res = run(pump)
        assert bool(res.success)
        # the controller resolves the ring-up: tens of steps, not one
        assert int(res.n_steps) >= 10
        # exact ring-up of the driven linear mode, E = E_ss (1 - e^{-lam tau})
        # with lam = alpha_tot + i delta_0 per round trip
        lam = A_TOT + 1j * T_R * float(pump.detuning)
        tau = lifetimes * LIFETIME / T_R
        ring_up = 1 - np.exp(-lam * tau)
        expected = abs(1 - THETA / lam * ring_up) ** 2
        field = np.sqrt(THETA * float(pump.power)) / lam * ring_up
        mode0 = complex(jnp.fft.ifft(res.field[-1])[0])
        # law x measured x 3: the drive alone sets the local error, which scales
        # as h^5, so a step at the tolerance has h ~ rtol^(1/5) and the global
        # error goes as rtol^(4/5). Measured at rtol 1e-5 to 1e-8 (largest
        # over zeta0 = -2, 0, 3): field 0.152 rtol^(4/5), transmission
        # 0.116 rtol^(4/5).
        assert abs(mode0 - field) <= 3 * 0.152 * rtol**0.8 * abs(field)
        assert abs(float(res.transmission[-1]) - expected) <= 3 * 0.116 * rtol**0.8


@pytest.mark.parametrize("f2", [1e-8, 0.5])
@pytest.mark.parametrize("start", ["zeros", "vacuum"])
def test_a_weak_field_is_stepped_to_the_tolerance(f2, start):
    # far below threshold the field is drive-dominated: the step control must
    # see the drive whatever gamma does (f2 = 1e-8 is nearly linear, 0.5 is a
    # flat state below the bistability with a weak Kerr shift)
    r = ring(0.2)
    grid = r.grid(16)
    pump = pump_of(r, grid, 2.0, f2)
    field = (
        jnp.zeros(16, complex)
        if start == "zeros"
        else kx.vacuum_noise(r, grid, key=jax.random.PRNGKey(0))
    )
    t = jnp.asarray([10 * LIFETIME])
    rtol = kx.SolverOptions().rtol
    res = kx.evolve(field, r, grid, pump=pump, t=t)
    assert bool(res.success)
    # 200 steps per lifetime: the reference is converged (1000 and 400 per
    # lifetime agree to round-off), its own error is far below the tolerance
    k = 2000
    ref = kx.evolve(
        field,
        r,
        grid,
        pump=pump,
        t=t,
        options=kx.SolverOptions(max_steps=k),
        schedule=uniform_schedule(k, k),
    )
    # law x measured x 3: drive-dominated runs follow 0.156 rtol^(4/5) (local
    # error h^5, see L6), Kerr-dominated ones 1.09 rtol (the embedded estimate,
    # local error h^4); both measured at rtol 1e-6 and 1e-8, zeros and vacuum
    law = max(0.156 * rtol**0.8, 1.09 * rtol)
    assert field_relative(res.field[-1], ref.field[-1]) <= 3 * law


@pytest.fixture(scope="module")
def warm():
    """A nonlinear 16-mode ring with a perturbed flat state (adaptive steps work)."""
    r = ring(0.2)
    grid = r.grid(16)
    pump = pump_of(r, grid, 2.0, 2.0)
    flat = jnp.fft.ifft(kx.homogeneous_state(r, grid, pump, branch="lower"))
    seed = jnp.fft.fft(flat.at[3].add(1e-2 * flat[0]))
    return r, grid, pump, seed


def test_the_result_holds_the_snapshots_and_their_line_observables(warm):
    r, grid, pump, seed = warm
    t = jnp.asarray([0.0, LIFETIME, 3 * LIFETIME])
    res = kx.evolve(seed, r, grid, pump=pump, t=t)
    assert res.field.shape == (3, 16)
    # t = 0 is the input field, through one fft(ifft(.)) round trip: 4 eps
    assert float(jnp.max(jnp.abs(res.field[0] - seed))) <= 4 * EPS * float(
        jnp.max(jnp.abs(seed))
    )
    assert res.mode_index.shape == (16,)
    assert list(np.asarray(res.mode_index[:3])) == [0, 1, 2]
    assert res.mode_power.shape == (3, 16)
    assert res.intracavity_power.shape == (3,)
    assert res.through_port.shape == (3, 16)
    assert res.transmission.shape == (3,)
    assert res.comb_power.shape == (3, 16)
    assert res.detuning.shape == (3,)
    assert np.array_equal(res.detuning, np.full(3, float(pump.detuning)))
    assert res.dispersion_band is None
    assert res.energy_outside_band is None
    assert int(res.n_steps) == int(jnp.sum(res.schedule.accepted)) > 0
    # Parseval: the mean power is the sum of the line powers
    assert np.allclose(
        res.intracavity_power, jnp.sum(res.mode_power, axis=-1), rtol=1e-14, atol=0
    )
    assert "EvolutionResult" in repr(res)


def test_the_detuning_trace_follows_the_scan(warm):
    r, grid, pump, seed = warm
    scan = kx.DetuningScan(
        t=jnp.asarray([0.0, 2 * LIFETIME]), detuning=jnp.asarray([0.0, 4e8])
    )
    t = jnp.asarray([0.0, LIFETIME, 2 * LIFETIME, 5 * LIFETIME])
    res = kx.evolve(seed, r, grid, pump=pump.replace(detuning=scan), t=t)
    assert np.allclose(res.detuning, [0.0, 2e8, 4e8, 4e8], rtol=1e-14, atol=0)


def test_the_detuning_trace_at_a_jump_is_the_value_after_it(warm):
    r, grid, pump, seed = warm
    # a jump from 1e8 to 4e8 at t = LIFETIME: the phase is continuous and its
    # right-hand derivative at the knot is the post-jump value
    scan = kx.DetuningScan(
        t=jnp.asarray([0.0, LIFETIME, LIFETIME, 2 * LIFETIME]),
        detuning=jnp.asarray([0.0, 1e8, 4e8, 4e8]),
    )
    t = jnp.asarray([0.0, LIFETIME / 2, LIFETIME, 2 * LIFETIME])
    res = kx.evolve(seed, r, grid, pump=pump.replace(detuning=scan), t=t)
    expected = np.array([0.0, 0.5e8, 4e8, 4e8])
    # R: measured relative error 0 on all four snapshots (a division and a
    # product per value); the bound is the floor of 3 eps
    assert np.allclose(res.detuning, expected, rtol=3 * EPS, atol=0)


# --- L5: MI growth rate ---


def test_l05_mi_growth_rate():
    d2, zeta0, f2, mu = 0.02, 1.0, 3.0, 11
    r = ring(d2)
    grid = r.grid(64)
    pump = pump_of(r, grid, zeta0, f2)
    # the homogeneous state from the cubic rho (1 + (zeta0 - rho)^2) = f^2
    roots = np.roots([1, -2 * zeta0, 1 + zeta0**2, -f2])
    rho = float(roots[np.abs(roots.imag) < 1e-9][0].real)
    flat = jnp.fft.ifft(kx.homogeneous_state(r, grid, pump, branch="upper"))
    # the same power as the cubic's, rho = gamma L |E|^2 / alpha_tot, gamma = 1
    assert abs(float(jnp.abs(flat[0]) ** 2) * LENGTH / A_TOT - rho) <= 1e-12 * rho
    spectrum = flat.at[mu].set(1e-10 * flat[0])
    rtol = 1e-8
    n = 21
    t = jnp.linspace(0.0, 20 * LIFETIME, n)
    res = kx.evolve(
        jnp.fft.fft(spectrum),
        r,
        grid,
        pump=pump,
        t=t,
        options=kx.SolverOptions(rtol=rtol),
    )
    amp = np.asarray(jnp.abs(jnp.fft.ifft(res.field, axis=-1)[:, mu]))
    half = slice(n // 2, n)
    fitted = np.polyfit(np.asarray(t)[half], np.log(amp[half]), 1)[0]
    gain = -1 + math.sqrt(rho**2 - (zeta0 + d2 * mu**2 - 2 * rho) ** 2)
    expected = gain * KAPPA / 2
    # A: measured 3.7e-7 to 3.9e-6 relative on mu = 8, 11, 14 at rtol 1e-8; x3.
    assert fitted == pytest.approx(expected, rel=3 * 3.9e-6 + 1e-6)


# --- the Newton soliton as the reference of the stepping error (L15, L16) ---


@pytest.fixture(scope="module")
def stationary():
    r = ring(0.072)
    grid = r.grid(256)
    pump = pump_of(r, grid, 10.0, 20.0)
    ref = kx.steady_state(kx.soliton_ansatz(r, grid, pump), r, grid, pump=pump)
    assert bool(ref.success)
    return r, grid, pump, ref


@pytest.mark.parametrize(
    ("method", "rtol", "law"),
    [
        ("rk4ip", 1e-6, lambda rtol: 3 * 15.7 * rtol),
        ("rk4ip", 1e-8, lambda rtol: 3 * 15.7 * rtol),
        # split step: the error follows rtol^(2/3) (second order)
        ("split_step", 1e-6, lambda rtol: 3 * 0.39 * rtol ** (2 / 3)),
    ],
)
def test_l15_a_stepped_soliton_stays_on_the_newton_state(stationary, method, rtol, law):
    r, grid, pump, ref = stationary
    res = kx.evolve(
        ref.field,
        r,
        grid,
        pump=pump,
        t=jnp.asarray([LIFETIME]),
        options=kx.SolverOptions(method=method, rtol=rtol),
    )
    assert bool(res.success)
    # A: law x measured x 3 (field error 15.7 rtol for RK4IP, 0.39 rtol^(2/3)
    # for the split step, flat over horizons of 0.5 to 5 lifetimes).
    assert field_relative(res.field[-1], ref.field) <= law(rtol)
    assert comb_relative(res, ref) <= law(rtol)


@pytest.fixture(scope="module")
def drifting():
    r = ring(0.2, beta3=2e-39, raman=True)
    grid = r.grid(128)
    pump = pump_of(r, grid, 10.0, 20.0)
    ref = kx.steady_state(kx.soliton_ansatz(r, grid, pump), r, grid, pump=pump)
    assert bool(ref.success)
    return r, grid, pump, ref


def test_l16_a_drifting_soliton_follows_the_newton_drift(drifting):
    r, grid, pump, ref = drifting
    rtol = 1e-6
    t_end = LIFETIME
    res = kx.evolve(
        ref.field,
        r,
        grid,
        pump=pump,
        t=jnp.asarray([t_end]),
        options=kx.SolverOptions(rtol=rtol),
    )
    # in the drifting frame the state is stationary, so in the lab frame the
    # spectrum picks up the phase exp(-i w mu n) after n round trips
    w = -2 * math.pi * float(ref.drift) * T_R / grid.time_window
    n_rt = t_end / T_R
    mu = np.asarray(ref.mode_index)
    shifted = jnp.fft.fft(jnp.fft.ifft(ref.field) * np.exp(-1j * w * mu * n_rt))
    # the drift must matter, or the test would pass on an unshifted state
    assert field_relative(ref.field, shifted) > 1e3 * rtol
    # A: 37 rtol measured at one lifetime (the error grows with the horizon), x3.
    assert field_relative(res.field[-1], shifted) <= 3 * 37 * rtol
    # the phase slope of the evolved spectrum against the reference recovers the
    # accumulated translation w n over the modes that carry the soliton
    s_ref = jnp.fft.ifft(ref.field)
    ratio = jnp.fft.ifft(res.field[-1]) * jnp.conj(s_ref)
    core = np.abs(np.asarray(s_ref)) ** 2 > 1e-4 * float(jnp.max(jnp.abs(s_ref) ** 2))
    order = np.argsort(mu[core])
    phase = np.unwrap(np.angle(np.asarray(ratio)[core][order]))
    slope = np.polyfit(mu[core][order], phase, 1)[0]
    # A: the fitted slope inherits the 3 x 37 rtol field error as a relative
    # error of w n; the distance w n is the drift times the round trips.
    assert slope == pytest.approx(-w * n_rt, rel=3 * 37 * rtol / abs(w * n_rt) + 1e-9)


# --- L17: the detuning ramp is integrated to fourth order ---


def test_l17_a_detuning_ramp_converges_at_fourth_order():
    r = ring(0.2)
    grid = r.grid(16)
    pump0 = pump_of(r, grid, 0.0, 1.0)
    start = kx.homogeneous_state(r, grid, pump0, branch="lower")
    t_end = 20 * LIFETIME
    scan = kx.DetuningScan(
        t=jnp.asarray([0.0, t_end]), detuning=jnp.asarray([0.0, 4 * KAPPA / 2])
    )
    pump = pump0.replace(detuning=scan)
    base, slots = 200, 3200
    ks = [base * 2**i for i in range(5)]
    opts = kx.SolverOptions(max_steps=slots)

    # one compile for every step count: the schedule is a traced input
    @jax.jit
    def final(schedule):
        return kx.evolve(
            start,
            r,
            grid,
            pump=pump,
            t=jnp.asarray([t_end]),
            options=opts,
            schedule=schedule,
        ).field[-1]

    finals = [final(uniform_schedule(k, slots)) for k in ks]
    errors = [field_relative(f, finals[-1]) for f in finals[:-1]]
    slope = -np.polyfit(np.log2(ks[:-1]), np.log2(errors), 1)[0]
    # O: Strang-free exact phase makes RK4IP fourth order; measured 3.98-4.02.
    assert 3.8 <= slope <= 4.2, (slope, errors)


# --- L18: gradients on a frozen schedule (Taylor test) ---


def scan_problem(n_steps):
    """The L18 objective ``comb(q)`` on ``n_steps`` equal steps of a 400-slot budget.

    ``q`` is (detuning at the first knot, at the second, time of the second knot,
    beta2, pump power, gamma, group index), and ``base`` is its value.
    """
    r0 = ring(0.2)
    grid = r0.grid(64)
    pump0 = pump_of(r0, grid, 4.0, 6.0)
    seed = kx.soliton_ansatz(r0, grid, pump0)
    t_end = 2 * LIFETIME
    base = jnp.asarray(
        [
            3.5 * KAPPA / 2,  # detuning at the first knot, rad/s
            4.5 * KAPPA / 2,  # at the second
            LIFETIME,  # time of the second knot, s
            beta2_of(0.2),
            float(pump0.power),
            1.0,  # gamma
            NG,
        ]
    )
    fixed = uniform_schedule(n_steps, 400)

    def comb(q):
        wg = kx.Waveguide(
            dispersion=[q[3], 0.0],
            gamma=q[5],
            alpha=ALPHA,
            shock_time=0.0,
            carrier_frequency=F0,
        )
        res_ = kx.Resonator(
            waveguide=wg, length=LENGTH, coupling=THETA, group_index=q[6]
        )
        scan = kx.DetuningScan(t=jnp.stack([0.0 * q[2], q[2]]), detuning=q[:2])
        out = kx.evolve(
            seed,
            res_,
            grid,
            pump=kx.Pump(power=q[4], detuning=scan),
            t=jnp.asarray([t_end]),
            options=kx.SolverOptions(max_steps=400),
            schedule=fixed,
        )
        return jnp.sum(out.comb_power[-1][1:]) / out.pump.power

    return comb, base


@pytest.fixture(scope="module")
def taylor():
    comb, base = scan_problem(400)
    return jax.jit(comb), jax.jit(lambda q, d: jax.jvp(comb, (q,), (d,))), base


def test_l18_taylor_remainder_of_the_scan_gradient_is_second_order(taylor):
    comb, jvp, base = taylor
    names = ["za", "zb", "knot", "beta2", "power", "gamma", "t_r", "joint"]
    # relative directions; t_R moves the frame by dt_R N_RT / T_w windows, which
    # is smooth only while that stays far below 1/N, so its relative step is
    # eps x 1e-3 <= 1e-6 (N_RT = 374 round trips, N = 64: 0.024 bins at most);
    # a smaller one sinks the remainder (1e-14) into the round-off floor
    scale = np.where(np.arange(7) == 6, 1e-3, 1.0)
    c0 = float(comb(base))
    eps = 1e-3 * 2.0 ** -np.arange(6)
    for name in names:
        d = np.ones(7) if name == "joint" else np.eye(7)[names.index(name)]
        d = jnp.asarray(d * scale * np.asarray(base))
        _, g = jvp(base, d)
        rem = np.array(
            [abs(float(comb(base + e * d)) - c0 - e * float(g)) for e in eps]
        )
        # T: the remainder is eps^2 H / 2; the three smallest eps are asymptotic
        # for every direction (P and gamma are pre-asymptotic at the largest);
        # measured 1.9993-2.0000 on all eight.
        slope = np.polyfit(np.log(eps[-3:]), np.log(rem[-3:]), 1)[0]
        assert 1.9 <= slope <= 2.1, (name, slope, rem)


# --- block replay: the L18 scan on 150 of 400 slots, against one block ---


@pytest.fixture(scope="module")
def scan_gradients(block_replay):
    """Value, reverse gradient and forward derivatives, block and single-block replay.

    The gradients are scaled by ``base`` (a relative change of each parameter). The
    schedule leaves 7 full blocks, 1 partial block and 12 skipped ones. The patch
    reaches only programs traced after it, so each run traces fresh functions, and
    the scan lengths of the traced program show that it reached them.
    """
    comb, base = scan_problem(150)
    assert _replay._block_shape(400) == (20, 20)
    b = np.asarray(base)

    def run(blocks):
        def fresh(q):  # a new function object: no trace of the other run is reused
            return comb(q)

        lengths = block_replay.scan_lengths(fresh, base)
        assert (20 in lengths, 400 in lengths) == (blocks, not blocks), lengths
        value = float(jax.jit(fresh)(base))
        grad = np.asarray(jax.jit(jax.grad(fresh))(base)) * b
        jvp = jax.jit(lambda q, d: jax.jvp(fresh, (q,), (d,))[1])
        forward = np.array(
            [float(jvp(base, jnp.asarray(np.eye(7)[i]) * base[i])) for i in range(7)]
        )
        return value, grad, forward

    block = run(blocks=True)
    with block_replay.single():
        single = run(blocks=False)
    return block, single


def test_block_replay_of_the_scan_matches_the_single_block_replay(scan_gradients):
    (j_block, g_block, _), (j_single, g_single, _) = scan_gradients
    # R: one rounding per step in the forward, 3 n eps relative, n = 150 steps
    # (measured 0).
    assert abs(j_block - j_single) <= 3 * 150 * EPS * abs(j_single)
    # R: blocking regroups the cotangent sums, each rounded again and amplified by
    # its condition number; normwise over the gradient scaled by the parameters. The
    # group-index cotangent is a sum of large cancelling terms (no closed law for its
    # condition number) and carries all of the gap (2.4e-13 to 6.8e-12 on its own);
    # the other six agree to 6e-15. 3 x the worst over n in {150, 400} and block
    # sizes {20, 7, 3} (2.95e-12, jax 0.8.3).
    gap = np.linalg.norm(g_block - g_single) / np.linalg.norm(g_single)
    assert gap <= 3 * 2.95e-12, gap


def test_block_replay_of_the_scan_forward_mode_agrees_with_reverse_mode(
    scan_gradients,
):
    (_, g_block, f_block), _ = scan_gradients
    # R: the two modes sum the same products in opposite orders, so the gap is a
    # rounding amplified by the condition number of the cancelling group-index sum
    # (no closed law). Scaled normwise over the 7 parameters; 3 x the
    # worst measured (2.88e-12, jax 0.12.1; 1.81e-12 on 0.8.3).
    gap = np.linalg.norm(f_block - g_block) / np.linalg.norm(g_block)
    assert gap <= 3 * 2.88e-12, gap


# --- L19: jit against eager ---


def test_l19_jit_and_eager_evolve_agree(warm):
    r, grid, pump, seed = warm
    t = jnp.asarray([0.0, 5 * LIFETIME])

    def run(res_, pump_):
        return kx.evolve(seed, res_, grid, pump=pump_, t=t)

    eager = run(r, pump)
    jitted = jax.jit(run)(r, pump)
    assert np.array_equal(eager.schedule.accepted, jitted.schedule.accepted)
    fe, fj = np.asarray(eager.schedule.fractions), np.asarray(jitted.schedule.fractions)
    # R: the fractions lie in [0, 1] and come from different fusions of the same
    # operations; measured difference 0 here, and the bound is the floor of three
    # eps on a unit-size quantity
    np.testing.assert_allclose(fe, fj, rtol=0, atol=3 * EPS)
    scale = float(jnp.max(jnp.abs(eager.field)))
    # R: the two programs run the same operations in a possibly different fusion
    # order: 3 x 1.3e-15 relative (round-off of the 16-point transforms).
    assert float(jnp.max(jnp.abs(eager.field - jitted.field))) <= 4e-15 * scale
    assert bool(jitted.success)


def test_a_recorded_schedule_replays_the_same_field(warm):
    r, grid, pump, seed = warm
    t = jnp.asarray([0.0, 5 * LIFETIME])
    planned = kx.evolve(seed, r, grid, pump=pump, t=t)

    def replay(power):
        out = kx.evolve(
            seed,
            r,
            grid,
            pump=pump.replace(power=power),
            t=t,
            schedule=planned.schedule,
        )
        return jnp.sum(out.comb_power[-1]), out

    # the schedule is data: a gradient flows to the pump, not into the schedule
    (_, replayed), g = jax.jit(jax.value_and_grad(replay, has_aux=True))(pump.power)
    assert np.isfinite(float(g))
    scale = float(jnp.max(jnp.abs(planned.field)))
    # R: planner and replay run the same steps but the replay rebuilds each step
    # as fraction x segment length, so each of the K accepted steps differs by
    # an ulp: the bound is c K eps with c = 25 measured (K = 77, 4.3e-13), x3.
    steps = int(planned.n_steps)
    assert float(jnp.max(jnp.abs(planned.field - replayed.field))) <= (
        3 * 25 * steps * EPS * scale
    )
    assert bool(replayed.success)


# --- L21: error paths ---


def test_l21_t_errors_speak_of_time_in_seconds(warm):
    r, grid, pump, seed = warm
    for bad in (-1e-9, [0.0, 2e-9, 1e-9], [0.0, np.nan], [[0.0, 1e-9]], []):
        with pytest.raises(ValueError, match=r"\bt\b"):
            kx.evolve(seed, r, grid, pump=pump, t=bad)
    with pytest.raises(ValueError, match="in s"):
        kx.evolve(seed, r, grid, pump=pump, t=-1.0)


def test_l21_field_and_grid_are_checked(warm):
    r, grid, pump, seed = warm
    with pytest.raises(ValueError, match="shape"):
        kx.evolve(jnp.zeros(8, complex), r, grid, pump=pump, t=[1e-9])
    bad = grid.replace(time_window=grid.time_window * (1 + 1.0 / 16))
    with pytest.raises(ValueError, match=r"resonator\.grid"):
        kx.evolve(seed, r, bad, pump=pump, t=[1e-9])
    # just inside the boundary |T_w / t_R - 1| N < 1 the run is accepted
    ok = grid.replace(time_window=grid.time_window * (1 + 0.99 / 16))
    out = kx.evolve(seed, r, ok, pump=pump, t=[1e-12])
    assert out.field.shape == (1, 16)


def test_l21_schedule_must_match_the_options_and_the_times(warm):
    r, grid, pump, seed = warm
    with pytest.raises(ValueError, match=r"len\(t\)"):
        kx.evolve(
            seed,
            r,
            grid,
            pump=pump,
            t=[1e-9, 2e-9],
            schedule=uniform_schedule(10, 4096),
        )


def test_l21_a_budget_that_is_too_small_names_the_segment_and_the_remedy(warm):
    r, grid, pump, seed = warm
    t = jnp.asarray([0.0, 40 * LIFETIME])
    tiny = kx.SolverOptions(max_steps=8)
    with pytest.raises(PropagationError) as info:
        kx.evolve(seed, r, grid, pump=pump, t=t, options=tiny)
    msg = str(info.value)
    assert "the step budget max_steps=8 ran out in segment 1 (t from 0 s to " in msg
    assert msg.endswith(
        "Raise max_steps, loosen rtol, or add t values to split the segment."
    )
    # throw=False: the failure is data, and a replay of the truncated schedule
    # refuses with a message in t
    soft = kx.evolve(seed, r, grid, pump=pump, t=t, options=tiny.replace(throw=False))
    assert not bool(soft.success)
    assert bool(jnp.all(jnp.isnan(soft.field[-1])))
    with pytest.raises(ValueError, match=r"segment 1 \(t from"):
        kx.evolve(seed, r, grid, pump=pump, t=t, options=tiny, schedule=soft.schedule)


def test_l21_a_decreasing_traced_time_is_reported_in_t(warm):
    r, grid, pump, seed = warm

    @jax.jit
    def run(t):
        return kx.evolve(seed, r, grid, pump=pump, t=t).field

    with pytest.raises(Exception, match="t decreases at segment 1"):
        run(jnp.asarray([2e-9, 1e-9])).block_until_ready()


def test_public_names_are_exported():
    for name in ("EvolutionResult", "evolve"):
        assert name in kx.__all__
        assert hasattr(kx, name)
