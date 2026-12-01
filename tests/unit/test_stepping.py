"""The shared stepping core: additive drive, exact scan phase, axis-aware messages."""

import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants
import scipy.integrate

import kerrax as kx
from kerrax import _planner, _replay
from kerrax._constants import HBAR, C
from kerrax._replay import replay
from kerrax._steppers import (
    Medium,
    ScanKnots,
    nonlinear,
    rk4ip_step,
    scan_phase,
    split_step,
)
from kerrax._stepping import (
    T_AXIS,
    Z_AXIS,
    _check_schedule,
    _checked_positions,
    _failure_message,
    plan_and_replay,
)

EPS = float(np.finfo(np.float64).eps)


# -- constants ---------------------------------------------------------------------


def test_exact_constants():
    assert scipy.constants.c == C == 299792458.0
    # h is exact in SI 2019; $\hbar=h/2\pi$ is one division, so two eps cover the
    # rounding of the two sides.
    assert pytest.approx(scipy.constants.h / (2 * np.pi), rel=2 * EPS) == HBAR


# -- the scan phase ----------------------------------------------------------------

KNOT_T = np.array([0.5, 1.0, 1.0, 2.0])  # a jump at 1.0
KNOT_W = np.array([1.0, 2.0, 4.0, 3.0])


def _reference_phase(t, knot_t, knot_w):
    """$\\int_0^t w$ by adaptive quadrature broken at the knots."""

    def w(x):
        return np.interp(x, knot_t, knot_w)

    inner = [k for k in np.unique(knot_t) if 0 < k < t]
    return scipy.integrate.quad(
        w, 0.0, t, points=inner or None, epsabs=0, epsrel=2e-14
    )[0]


def test_scan_phase_matches_fine_quadrature_with_a_repeated_knot():
    knots = ScanKnots(jnp.asarray(KNOT_T), jnp.asarray(KNOT_W))
    ts = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0])
    got = np.asarray(jax.vmap(lambda t: scan_phase(knots, t))(jnp.asarray(ts)))
    ref = np.array([_reference_phase(t, KNOT_T, KNOT_W) for t in ts])
    # R: a few cumulative sums and one quadratic; measured 2.8e-16 relative
    # (1.25 eps) against the quadrature, bound 3 x measured.
    np.testing.assert_allclose(got, ref, rtol=3 * 2.8e-16, atol=0)
    assert float(scan_phase(knots, jnp.asarray(0.0))) == 0.0


def test_scan_phase_derivative_is_the_detuning():
    knots = ScanKnots(jnp.asarray(KNOT_T), jnp.asarray(KNOT_W))
    ts = np.array([0.2, 0.7, 1.4, 1.9, 2.5])  # away from the knots
    d = jax.vmap(jax.grad(lambda t: scan_phase(knots, t)))(jnp.asarray(ts))
    np.testing.assert_allclose(d, np.interp(ts, KNOT_T, KNOT_W), rtol=4 * EPS, atol=0)


def test_scan_phase_single_knot_is_constant_detuning():
    knots = ScanKnots(jnp.asarray([0.4]), jnp.asarray([3.0]))
    for t in (0.1, 0.4, 2.0):
        assert float(scan_phase(knots, jnp.asarray(t))) == pytest.approx(
            3.0 * t, rel=4 * EPS
        )


def test_scan_phase_decreasing_traced_knots_are_nan():
    knots = ScanKnots(jnp.asarray([1.0, 0.5]), jnp.asarray([1.0, 2.0]))
    assert bool(jnp.isnan(scan_phase(knots, jnp.asarray(2.0))))


# -- scalar ODE: orders of the steppers with a drive and a scan -----------------------

# Knots on the step boundaries of every step count used below (T/n is a divisor of
# 0.75), where the order of the scheme is what is measured; knots inside steps are
# a separate test.
SCAN_T = np.array([0.0, 0.75, 1.5, 2.25])
SCAN_W = np.array([2.0, -3.0, 4.0, 1.0])
INNER_T = np.array([0.0, 0.8, 1.7, 2.9])  # never a multiple of T/n for odd n
U0 = 0.7 + 0.2j
PUMP = 1.5
T_END = 3.0


def _scalar_medium(scan_t=SCAN_T, scan_w=SCAN_W):
    return Medium(
        linear=jnp.zeros(1, dtype=jnp.complex128),
        gamma=jnp.asarray(0.0, dtype=jnp.complex128),
        fraction=None,
        raman_transfer=None,
        tau_shock=jnp.asarray(0.0),
        offset_omega=jnp.zeros(1),
        drive=jnp.asarray([PUMP], dtype=jnp.complex128),
        scan=ScanKnots(jnp.asarray(scan_t), jnp.asarray(scan_w)),
    )


@functools.cache
def _exact_scalar(scan_t, scan_w):
    """$\\dot u=-i\\Delta\\omega(t)u+p$ by DOP853 between the knots (tuples)."""
    u = np.array([U0.real, U0.imag])
    edges = [0.0, *[k for k in np.unique(scan_t) if 0 < k < T_END], T_END]
    for a, b in itertools.pairwise(edges):

        def rhs(t, y):
            z = y[0] + 1j * y[1]
            dz = -1j * np.interp(t, scan_t, scan_w) * z + PUMP
            return [dz.real, dz.imag]

        u = scipy.integrate.solve_ivp(
            rhs, (a, b), u, method="DOP853", rtol=1e-13, atol=1e-15
        ).y[:, -1]
    return u[0] + 1j * u[1]


@functools.partial(jax.jit, static_argnums=0)
def _fixed_steps(step, medium, n):
    # n is traced: one compile per stepper serves every step count and scan
    h = T_END / n
    s = jnp.asarray([U0], dtype=jnp.complex128)
    return jax.lax.fori_loop(0, n, lambda k, s: step(s, h, medium, t=k * h), s)[0]


def _order(step, scan_t, scan_w, ns):
    medium = _scalar_medium(scan_t, scan_w)
    ref = _exact_scalar(tuple(scan_t), tuple(scan_w))
    errs = [abs(complex(_fixed_steps(step, medium, n)) - ref) for n in ns]
    slope = np.polyfit(np.log(1.0 / np.asarray(ns)), np.log(errs), 1)[0]
    return slope, errs


def test_rk4ip_order_with_drive_and_scan():
    slope, errs = _order(rk4ip_step, SCAN_T, SCAN_W, [12, 24, 48, 96])
    assert errs[-1] > 1e3 * EPS  # above the round-off floor
    assert 3.8 <= slope <= 4.2, (slope, errs)


def test_split_step_order_with_drive_and_scan():
    slope, errs = _order(split_step, SCAN_T, SCAN_W, [24, 48, 96, 192])
    assert errs[-1] > 1e3 * EPS
    assert 1.8 <= slope <= 2.2, (slope, errs)


def test_knots_inside_steps_cost_one_step_of_order_three():
    # The rate has a kink at a knot, so $e^{i\Phi}$ has a jump in its second
    # derivative: one step per knot loses one order (local error $h^3$, law). The
    # measured constant is $err\,(n/T)^3\le0.093$ for n = 13..509 (RK4IP); the
    # bound takes x3. The planner's error control resolves that step.
    ns = [13, 29, 61, 127, 253, 509]
    _, errs = _order(rk4ip_step, INNER_T, SCAN_W, ns)
    for n, e in zip(ns, errs, strict=True):
        assert e <= 3 * 0.093 * (T_END / n) ** 3, (n, e)


def test_a_jump_in_the_scan_is_integrated_exactly():
    # a jump (repeated knot) on a step boundary: Phi stays continuous, order 4
    scan_t = np.array([0.0, 1.0, 1.0, 2.25])
    scan_w = np.array([2.0, 2.0, -3.0, 1.0])
    slope, errs = _order(rk4ip_step, scan_t, scan_w, [12, 24, 48, 96])
    assert 3.8 <= slope <= 4.2, (slope, errs)


# -- the drive and the unchanged GNLSE path -------------------------------------------


def _gnlse_medium(n=16):
    rng = np.random.default_rng(3)
    om = 2 * np.pi * np.fft.fftfreq(n, 1e-14)
    return Medium(
        linear=jnp.asarray(-0.3 + 1j * 2e-26 * om**2),
        gamma=jnp.asarray(0.1 + 0.01j),
        fraction=None,
        raman_transfer=None,
        tau_shock=jnp.asarray(1e-15),
        offset_omega=jnp.asarray(om),
    ), jnp.asarray(rng.normal(size=n) + 1j * rng.normal(size=n))


def _reference_rk4ip(spectrum, h, medium):
    """The autonomous RK4IP written out, as before the drive and scan existed."""
    nl = nonlinear(medium)
    half = jnp.exp(medium.linear * (h / 2))
    ai = half * spectrum
    k1 = half * (h * nl(spectrum))
    k2 = h * nl(ai + k1 / 2)
    k3 = h * nl(ai + k2 / 2)
    k4 = h * nl(half * (ai + k3))
    return half * (ai + k1 / 6 + k2 / 3 + k3 / 3) + k4 / 6


def test_no_drive_no_scan_equals_the_autonomous_scheme():
    medium, s = _gnlse_medium()
    assert medium.drive is None
    assert medium.scan is None
    new = rk4ip_step(s, 0.01, medium)
    ref = _reference_rk4ip(s, 0.01, medium)
    # R: identical operations; only XLA fusion may differ, a few eps.
    assert float(jnp.linalg.norm(new - ref) / jnp.linalg.norm(ref)) < 8 * EPS


def test_the_drive_is_added_to_the_nonlinear_map():
    medium, s = _gnlse_medium()
    drive = jnp.zeros(16, dtype=jnp.complex128).at[0].set(0.7 - 0.2j)
    base = nonlinear(medium)(s)
    driven = nonlinear(medium._replace(drive=drive))(s)
    # R: the sum is formed in a different operation order than the map's own;
    # measured difference 0, bound the floor of three eps of the result's size.
    scale = float(np.max(np.abs(driven)))
    np.testing.assert_allclose(driven, base + drive, rtol=0, atol=3 * EPS * scale)


def test_a_constant_drive_on_a_decaying_mode_reaches_the_steady_state():
    # $\dot u=-a u+p$: the fixed point is $p/a$ and RK4IP stays on it to its
    # truncation error; for $ah=0.1$ that is below $10^{-6}$ relative.
    a, p = 2.0, 3.0
    medium = Medium(
        linear=jnp.asarray([-a + 0j]),
        gamma=jnp.asarray(0.0, dtype=jnp.complex128),
        fraction=None,
        raman_transfer=None,
        tau_shock=jnp.asarray(0.0),
        offset_omega=jnp.zeros(1),
        drive=jnp.asarray([p + 0j]),
    )
    s = jnp.asarray([p / a + 0j])
    out = rk4ip_step(s, 0.05, medium)
    assert abs(complex(out[0]) - p / a) < 1e-6 * p / a


# -- replay: time carried across slots and segments ------------------------------------


def _fractions(n_seg, n_slots, used):
    f = np.zeros((n_seg, n_slots))
    f[:, :used] = 1.0 / used
    return jnp.asarray(f)


def test_replay_carries_the_time_across_segments():
    medium = _scalar_medium()
    s0 = jnp.asarray([U0], dtype=jnp.complex128)
    # one segment of 12 steps, against 3 segments of 4 steps on the same step grid
    one = replay(s0, jnp.asarray([T_END]), _fractions(1, 16, 12), medium, "rk4ip")
    three = replay(s0, jnp.full(3, T_END / 3), _fractions(3, 16, 4), medium, "rk4ip")
    # R: the same 12 steps of the same length; start times differ by cumulative
    # sums of equal pieces, a few eps of 3 in t, times |Phi'|=4 over a step.
    assert abs(complex(three[-1, 0]) - complex(one[0, 0])) < 1e-13
    ref = _exact_scalar(tuple(SCAN_T), tuple(SCAN_W))
    # R: RK4IP is fourth order; its measured error for 12 steps is 7.5e-4, x3.
    assert abs(complex(one[0, 0]) - ref) < 2.3e-3


def test_replay_gradient_of_the_scan_matches_finite_differences():
    s0 = jnp.asarray([U0], dtype=jnp.complex128)
    fr = _fractions(2, 8, 6)
    dz = jnp.asarray([1.2, 1.8])

    @jax.jit
    def loss(w):
        m = _scalar_medium(scan_w=w)
        return jnp.abs(replay(s0, dz, fr, m, "rk4ip")[-1, 0]) ** 2

    w0 = jnp.asarray(SCAN_W)
    g = jax.jit(jax.grad(loss))(w0)
    # R: central differences with step d: round-off eps/d, truncation d^2 f'''/6;
    # d = 1e-5 gives about 1e-11 each on an O(1) loss, so 1e-7 has margin x1e3.
    d = 1e-5
    fd = np.array(
        [
            (loss(w0.at[i].add(d)) - loss(w0.at[i].add(-d))) / (2 * d)
            for i in range(len(SCAN_W))
        ]
    )
    np.testing.assert_allclose(g, fd, rtol=1e-7, atol=1e-9)


# -- block replay: edge shapes against the single-block replay -----------------------

BLOCK_K = 13  # prime: B = 4 blocks of 4 slots, 3 padding slots in the last block


def _edge_patterns(k):
    """Used slots per pattern, for the natural block size (call before patching)."""
    b = _replay._block_shape(k)[1]
    return {
        "n=1": [0],
        "n=B": list(range(b)),
        "n=B+1": list(range(b + 1)),
        "n=K": list(range(k)),
        "gap": [0, k - 1],
        # a used slot inside a block whose first slot is padding
        "interior": [b + 1],
        "tail": [k - 1],
    }


def _edge_fractions(k, used):
    # segment 1 has zero length and an all-zero row; segment 2 is full
    f = np.zeros((3, k))
    f[0, used] = 1.0 / len(used)
    f[2, :] = 1.0 / k
    return jnp.asarray(f)


def _edge_value_and_grad(method="rk4ip"):
    """Parameters and ``value_and_grad`` of the edge-shape loss (fractions are data)."""
    params = {
        "s0": jnp.asarray([U0], dtype=jnp.complex128),
        "dz": jnp.asarray([1.2, 0.0, 1.8]),
        "w": jnp.asarray(SCAN_W),
        "g": jnp.asarray(0.3 + 0.0j),
    }

    def loss(p, fr):
        m = _scalar_medium(scan_w=p["w"])._replace(gamma=p["g"])
        out = replay(p["s0"], p["dz"], fr, m, method)
        return jnp.sum(jnp.abs(out) ** 2), out

    return params, jax.value_and_grad(loss, has_aux=True)


def _flat_gradient(g):
    return np.concatenate(
        [np.atleast_1d(np.asarray(x)).ravel() for x in jax.tree_util.tree_leaves(g)]
    )


def _edge_runs(k, patterns, method="rk4ip"):
    """Forward and gradient per pattern; fractions traced, one jit per call."""
    params, vg = _edge_value_and_grad(method)
    fn = jax.jit(vg)
    res = {}
    for name, used in patterns.items():
        (_, out), g = fn(params, _edge_fractions(k, used))
        res[name] = (np.asarray(out), _flat_gradient(g))
    return res


def test_block_replay_matches_the_single_block_replay_on_edge_shapes(block_replay):
    patterns = _edge_patterns(BLOCK_K)
    params, vg = _edge_value_and_grad()
    fractions = _edge_fractions(BLOCK_K, [0])
    # the scan lengths show that the patch reaches the program: 4 blocks of 4 slots,
    # or one block of 13
    lengths = block_replay.scan_lengths(vg, params, fractions)
    assert 4 in lengths
    assert BLOCK_K not in lengths
    block = _edge_runs(BLOCK_K, patterns)
    with block_replay.single():
        lengths = block_replay.scan_lengths(vg, params, fractions)
        assert BLOCK_K in lengths
        assert 4 not in lengths
        single = _edge_runs(BLOCK_K, patterns)
    assert set(block) == {"n=1", "n=B", "n=B+1", "n=K", "gap", "interior", "tail"}
    for name in block:
        out_b, g_b = block[name]
        out_s, g_s = single[name]
        # R: one rounding per step in the forward, 3 n eps relative, n <= 26 steps
        # (measured 0).
        assert np.max(np.abs(out_b - out_s)) <= 3 * 26 * EPS * np.max(np.abs(out_s)), (
            name
        )
        # R: regrouping the reverse sums by block; normwise over the gradient of
        # (s0, dz, scan w, gamma), 3 x the worst of a 110-case sweep (2.8 eps),
        # 1.9e-15.
        assert np.linalg.norm(g_b - g_s) <= 1.9e-15 * np.linalg.norm(g_s), name


def test_vmap_over_the_edge_patterns_matches_the_loop():
    # batched fractions turn the slot and block conds into selects
    patterns = _edge_patterns(BLOCK_K)
    loop = _edge_runs(BLOCK_K, patterns)
    params, vg = _edge_value_and_grad()
    fractions = jnp.stack([_edge_fractions(BLOCK_K, u) for u in patterns.values()])
    (_, out), g = jax.jit(jax.vmap(vg, in_axes=(None, 0)))(params, fractions)
    for i, name in enumerate(patterns):
        out_l, g_l = loop[name]
        # R: the batched program is compiled differently (selects, fusion), so it
        # rounds differently; the single-block replay shows the same noise. 3 x the
        # worst measured forward (15.0 eps, jax 0.12.1), 1.0e-14 relative.
        assert np.max(np.abs(np.asarray(out[i]) - out_l)) <= 3 * 15.0 * EPS * np.max(
            np.abs(out_l)
        ), name
        g_v = _flat_gradient(jax.tree.map(lambda a, i=i: a[i], g))
        # R: the batched program sums the cotangents differently; normwise, 3 x the
        # worst measured (63.0 eps, jax 0.12.1), 4.2e-14. A structural error is O(1).
        assert np.linalg.norm(g_v - g_l) <= 3 * 63.0 * EPS * np.linalg.norm(g_l), name


def test_single_slot_blocks_equal_two_direct_steps():
    w = jnp.asarray(SCAN_W)
    s0 = jnp.asarray([U0], dtype=jnp.complex128)

    def medium(w):
        return _scalar_medium(scan_w=w)._replace(gamma=jnp.asarray(0.3 + 0.0j))

    def via_replay(w):
        return replay(s0, jnp.asarray([1.2, 1.8]), jnp.ones((2, 1)), medium(w), "rk4ip")

    def direct(w):
        a = rk4ip_step(s0, 1.2, medium(w), t=0.0)
        b = rk4ip_step(a, 1.8, medium(w), t=1.2)
        return jnp.stack([a, b])

    fa, fb = jax.jit(via_replay)(w), jax.jit(direct)(w)
    # R: the same two steps, but a scan against straight-line code compiles to
    # different op sequences; 3 x the worst measured, 11.7 eps relative (jax 0.8.3;
    # 0 on jax 0.12.1).
    assert np.max(np.abs(fa - fb)) <= 3 * 11.7 * EPS * np.max(np.abs(fb))

    def loss(f):
        return lambda w: jnp.sum(jnp.abs(f(w)) ** 2)

    ga = jax.jit(jax.grad(loss(via_replay)))(w)
    gb = jax.jit(jax.grad(loss(direct)))(w)
    # R: program structure differs (scan and cond against straight code), measured
    # 27.5 eps normwise; bound 3 x 27.5 eps.
    assert np.linalg.norm(ga - gb) <= 3 * 27.5 * EPS * np.linalg.norm(gb)


MEMORY_N = 256  # grid points of the memory-law fibre
MEMORY_K = (256, 4096)


def _gradient_temp_bytes(temp_bytes, k, n_points=MEMORY_N):
    """Temp bytes of the compiled gradient on ``k`` slots (compile only), or None."""
    t0 = 100e-15
    grid = kx.Grid(n_points, 40 * t0, 1550e-9)
    envelope = kx.sech_pulse(grid, peak_power=10.0, t0=t0)
    options = kx.SolverOptions(method="rk4ip", max_steps=k)

    def loss(gamma, fractions):
        guide = kx.Waveguide(
            dispersion=jnp.asarray([-2e-26]), gamma=gamma, shock_time=0.0
        )
        schedule = kx.StepSchedule(
            fractions=fractions,
            accepted=jnp.asarray([k]),
            rejected=jnp.asarray([0]),
            method="rk4ip",
        )
        res = kx.propagate(
            envelope, guide, grid, z=0.01, options=options, schedule=schedule
        )
        return jnp.sum(jnp.abs(res.envelope[-1]) ** 2)

    spec = jax.ShapeDtypeStruct((1, k), jnp.float64)
    return temp_bytes(jax.grad(loss), 0.1, spec)


def test_gradient_memory_grows_with_the_square_root_of_the_step_budget(
    block_replay, compiled_temp_bytes
):
    levels = [_replay._block_shape(k) for k in MEMORY_K]
    # the stored fields per segment are n_b + B: 32 at K = 256, 128 at K = 4096
    delta_fields = sum(n_b + b for n_b, b in levels[1:]) - sum(
        n_b + b for n_b, b in levels[:-1]
    )
    temp = [_gradient_temp_bytes(compiled_temp_bytes, k) for k in MEMORY_K]
    if None in temp:
        pytest.skip("this backend reports no compiled memory statistics")
    # R: the temp is (n_b + B) c1 + c0 fields of 16 N bytes; c0 cancels in the
    # increment, c1 measured 1.00 (jax 0.12.1) and 1.83 (jax 0.8.3), so 3 x 1.83.
    bound = 3 * 1.83 * delta_fields * 16 * MEMORY_N
    assert temp[1] - temp[0] <= bound
    # negative control: one block of K slots stores K fields; measured 3851 (jax
    # 0.12.1) to 9641 (jax 0.8.3) fields against a bound of 528
    with block_replay.single():
        single = [_gradient_temp_bytes(compiled_temp_bytes, k) for k in MEMORY_K]
    assert single[1] - single[0] > bound


def test_block_shape_invariants_for_every_budget():
    for k in range(1, 100_001):
        n_b, b = _replay._block_shape(k)
        assert b * b >= k > (b - 1) ** 2
        assert n_b == -(-k // b)
        assert 0 <= n_b * b - k < b
        assert n_b <= b


@pytest.mark.parametrize(
    ("k", "want"),
    [(1, (1, 1)), (5, (2, 3)), (13, (4, 4)), (16, (4, 4)), (400, (20, 20)),
     (512, (23, 23)), (20000, (141, 142))],
)  # fmt: skip
def test_block_shape_spot_pairs(k, want):
    assert _replay._block_shape(k) == want


# -- messages and checks by axis -----------------------------------------------------


def test_t_axis_failure_message_reads_as_the_spec():
    ts = np.array([1e-9, 1.5e-9, 2e-9, 3e-9])
    assert _failure_message(_planner.BUDGET, 3, ts, 4096, T_AXIS) == (
        "the step budget max_steps=4096 ran out in segment 3 (t from 2e-09 s to "
        "3e-09 s). Raise max_steps, loosen rtol, or add t values to split the "
        "segment."
    )


def test_z_axis_messages_are_the_gnlse_ones_byte_for_byte():
    zs = np.array([0.1, 0.25])
    where = "segment 1 (z from 0.1 m to 0.25 m)"
    assert _failure_message(_planner.BUDGET, 1, zs, 8, Z_AXIS) == (
        f"the step budget max_steps=8 ran out in {where}. Raise max_steps, "
        "loosen rtol, or add z positions to split the segment."
    )
    assert _failure_message(_planner.NON_FINITE, 1, zs, 8, Z_AXIS) == (
        f"the error estimate is not finite in {where}. Raise max_steps, loosen "
        "rtol, or add z positions to split the segment; check the input "
        "envelope and the waveguide for NaN or overflow."
    )
    assert _failure_message(_planner.FLOOR, 0, zs, 8, Z_AXIS) == (
        "the step size reached its floor in segment 0 (z from 0 m to 0.1 m). "
        "Raise max_steps, loosen rtol, or add z positions to split the segment."
    )
    assert _failure_message(_planner.DECREASING, 1, zs, 8, Z_AXIS) == (
        f"z decreases at {where}: the propagation positions must be nondecreasing."
    )
    assert _failure_message(_planner.INVALID_Z, 1, zs, 8, Z_AXIS) == (
        f"z is negative or not finite at {where}: the propagation positions "
        "must be finite, non-negative and nondecreasing."
    )


def test_non_finite_t_message_names_the_scan():
    msg = _failure_message(_planner.NON_FINITE, 0, np.array([1e-9]), 8, T_AXIS)
    assert "detuning scan" in msg
    assert "NaN" in msg


def test_checked_positions_messages_by_axis():
    with pytest.raises(ValueError, match=r"^t must be finite, non-negative and non"):
        _checked_positions([0.0, -1.0], T_AXIS)
    with pytest.raises(ValueError, match=r"positions in m along the waveguide"):
        _checked_positions([0.0, -1.0], Z_AXIS)
    with pytest.raises(ValueError, match=r"^t must hold at least one time"):
        _checked_positions([], T_AXIS)
    with pytest.raises(
        ValueError, match=r"^z must be a scalar or a 1-D array of positions in m"
    ):
        _checked_positions(np.zeros((2, 2)), Z_AXIS)
    assert _checked_positions(2e-9, T_AXIS).shape == (1,)


def test_check_schedule_messages_name_the_axis():
    opts = kx.SolverOptions(max_steps=4)
    sched = kx.StepSchedule(
        fractions=jnp.zeros((2, 4)),
        accepted=jnp.zeros(2),
        rejected=jnp.zeros(2),
    )
    with pytest.raises(ValueError, match=r"expected \(len\(t\), options.max_steps\)"):
        _check_schedule(sched, opts, jnp.zeros(3), T_AXIS)
    with pytest.raises(ValueError, match=r"expected \(len\(z\), options.max_steps\)"):
        _check_schedule(sched, opts, jnp.zeros(3), Z_AXIS)


# -- the generic plan and replay on a time axis --------------------------------------

GRID = kx.Grid(8, 1e-9, 1550e-9)


def _toy_build(params, grid):
    """A static builder: drive on modes 0 and 3, a scan, a fast phase on mode 3."""
    n = grid.n_points
    linear = jnp.zeros(n, dtype=jnp.complex128).at[3].set(params["rate"])
    drive = jnp.zeros(n, dtype=jnp.complex128).at[jnp.asarray([0, 3])].set(params["p"])
    return Medium(
        linear=linear,
        gamma=jnp.asarray(0.3 + 0j),
        fraction=None,
        raman_transfer=None,
        tau_shock=jnp.asarray(0.0),
        offset_omega=jnp.zeros(n),
        drive=drive,
        scan=ScanKnots(params["knot_t"], params["knot_w"]),
    )


def _params(rate=1j * 2.0):
    return {
        "rate": jnp.asarray(rate),
        "p": jnp.asarray(1.0 + 0j),
        "knot_t": jnp.asarray([0.0, 1.0, 2.0]),
        "knot_w": jnp.asarray([0.0, 3.0, -1.0]),
    }


def _run(ts, *, max_steps=64, params=None, rtol=1e-8):
    params = _params() if params is None else params
    env = jnp.ones(8, dtype=jnp.complex128)
    return plan_and_replay(
        env,
        params,
        jnp.asarray(ts),
        jnp.asarray(rtol),
        jnp.asarray(0.0),
        grid=GRID,
        method="rk4ip",
        max_steps=max_steps,
        callback=False,
        build=_toy_build,
        axis=T_AXIS,
    )


def test_plan_and_replay_on_a_time_axis_with_a_scan():
    ts = [0.7, 1.5, 3.0]
    out, fractions, accepted, _, code, _ = _run(ts, max_steps=512)
    assert int(code) == _planner.OK
    assert int(jnp.min(accepted)) > 0
    assert fractions.shape == (3, 512)
    medium = _toy_build(_params(), GRID)
    s0 = jnp.fft.ifft(jnp.ones(8, dtype=jnp.complex128))
    dz = jnp.diff(jnp.asarray(ts), prepend=0.0)
    # the planner's own steps replayed: the same operations, start times from a
    # running sum instead of the planner's position; measured 1.9e-15, x3
    again = jnp.fft.fft(replay(s0, dz, fractions, medium, "rk4ip"), axis=-1)
    err = float(jnp.linalg.norm(again - out) / jnp.linalg.norm(out))
    assert err < 6e-15, err
    # a fine fixed schedule (4096 steps per segment, RK4 error ~ (h/T)^4) as reference
    fine = jnp.full((3, 4096), 1.0 / 4096)
    ref = jnp.fft.fft(replay(s0, dz, fine, medium, "rk4ip"), axis=-1)
    # R: global error of RK4IP about 20 rtol (measured law of the adaptive
    # planner), x3 margin.
    assert float(jnp.linalg.norm(out - ref) / jnp.linalg.norm(ref)) < 60e-8


def test_a_time_axis_budget_failure_reads_with_t_in_seconds():
    params = _params(rate=1j * 400.0)
    out, _, _, _, code, segment = _run([1.0, 2.0], max_steps=1, params=params)
    assert int(code) == _planner.BUDGET
    msg = _failure_message(int(code), int(segment), np.array([1.0, 2.0]), 1, T_AXIS)
    assert msg.startswith("the step budget max_steps=1 ran out in segment ")
    assert "(t from " in msg
    assert msg.endswith("or add t values to split the segment.")
    assert bool(jnp.all(jnp.isnan(out[int(segment) :])))
