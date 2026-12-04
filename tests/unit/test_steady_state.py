"""Steady states of the LLE: Newton, drift, flat states, implicit gradients."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c

import kerrax as kx
from kerrax import _steady as st
from kerrax.errors import SteadyStateError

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


def beta2_of(d2):
    """The $\\beta_2$ giving the normalised dispersion $d_2=D_2/\\kappa$."""
    return -2 * A_TOT * d2 / (LENGTH * D1**2)


def ring(d2=0.2, *, beta3=0.0, raman=False, tpa=0.0, gamma=1.0, shock=0.0):
    wg = kx.Waveguide(
        dispersion=[beta2_of(d2), beta3],
        gamma=gamma * (1 + 1j * tpa),
        alpha=ALPHA,
        raman=kx.DampedOscillator() if raman else None,
        shock_time=shock,
        carrier_frequency=F0,
    )
    return kx.Resonator(waveguide=wg, length=LENGTH, coupling=THETA, group_index=NG)


def pump_of(resonator, grid, zeta0, f2):
    return kx.Pump.from_normalised(
        resonator, grid, normalised_pump=math.sqrt(f2), normalised_detuning=zeta0
    )


# --- options and errors ---


def test_options_defaults_and_validation():
    o = kx.SteadyStateOptions()
    assert o.tolerance == 64 * EPS
    assert o.max_iterations == 50
    assert o.throw is True
    assert hash(o) == hash(kx.SteadyStateOptions())
    assert o.replace(max_iterations=7).max_iterations == 7
    with pytest.raises(ValueError, match="tolerance"):
        kx.SteadyStateOptions(tolerance=0.0)
    with pytest.raises(ValueError, match="max_iterations"):
        kx.SteadyStateOptions(max_iterations=0)
    with pytest.raises(TypeError, match="throw"):
        kx.SteadyStateOptions(throw=1)


def test_l21_steady_state_error_is_a_runtime_error():
    assert issubclass(SteadyStateError, RuntimeError)
    assert kx.SteadyStateError is SteadyStateError


# --- L6 (steady part): the cold cavity ---


@pytest.mark.parametrize("zeta0", [-2.0, 0.0, 3.0])
def test_l06_cold_cavity_transmission(zeta0):
    r = ring(d2=0.2, gamma=0.0)
    grid = r.grid(16)
    pump = pump_of(r, grid, zeta0, 1.0).replace(power=1e-3)
    s = kx.steady_state(jnp.zeros(16, complex), r, grid, pump=pump)
    assert bool(s.success)
    delta0 = T_R * float(pump.detuning)
    expected = abs(1 - THETA / (A_TOT + 1j * delta0)) ** 2
    # B: the residual is below 64 eps of the term size, and the transmission
    # error is the field error times |dT/dE| <= 2 sqrt(theta) |E_out| / P^(1/2),
    # which is of the order of the residual itself; the bound is 3 x 64 eps.
    assert abs(float(s.transmission) - expected) <= 3 * 64 * EPS
    assert float(s.drift) == 0.0


def test_l21_steady_state_refuses_a_detuning_scan():
    r = ring()
    grid = r.grid(16)
    scan = kx.DetuningScan(t=jnp.asarray([0.0, 1e-9]), detuning=jnp.asarray([0.0, 1e9]))
    with pytest.raises(ValueError, match="DetuningScan"):
        kx.steady_state(
            jnp.zeros(16, complex), r, grid, pump=kx.Pump(power=1e-3, detuning=scan)
        )


def test_l21_steady_state_checks_the_field_shape_and_the_window():
    r = ring()
    grid = r.grid(16)
    pump = pump_of(r, grid, 1.0, 1.0)
    with pytest.raises(ValueError, match="shape"):
        kx.steady_state(jnp.zeros(8, complex), r, grid, pump=pump)
    bad = grid.replace(time_window=grid.time_window * (1 + 1.0 / 16))
    with pytest.raises(ValueError, match=r"resonator\.grid"):
        kx.steady_state(jnp.zeros(16, complex), r, bad, pump=pump)


# --- the shared soliton: Raman, beta_3 and two-photon loss ---

BETA3 = 2e-39  # s^3/m
TPA = 0.05


@pytest.fixture(scope="module")
def soliton():
    r = ring(0.2, beta3=BETA3, raman=True, tpa=TPA)
    grid = r.grid(128)
    pump = pump_of(r, grid, 4.0, 6.0)
    guess = kx.soliton_ansatz(r, grid, pump)
    s = kx.steady_state(guess, r, grid, pump=pump)
    return r, grid, pump, guess, s


def test_soliton_ansatz_is_the_background_plus_a_sech():
    r = ring(0.2)
    grid = r.grid(128)
    pump = pump_of(r, grid, 4.0, 6.0)
    e = kx.soliton_ansatz(r, grid, pump)
    assert e.shape == (128,)
    assert e.dtype == jnp.complex128
    bg = kx.homogeneous_state(r, grid, pump, branch="lower")[0]
    # the peak sits at T = 0 (index N/2) and rises by sqrt(2 zeta_0) in normalised
    # units, sqrt(alpha_tot / (Re gamma L)) in SI, over the background phase phi_0
    f, zeta0 = float(np.sqrt(6.0)), 4.0
    phi0 = math.acos(math.sqrt(8 * zeta0) / (math.pi * f))
    unit = math.sqrt(A_TOT / LENGTH)
    assert int(jnp.argmax(jnp.abs(e))) == 64
    phi = 2 * np.pi * (np.arange(128) - 64) / 128
    b = math.sqrt(zeta0 / 0.2)
    expected = bg + unit * math.sqrt(2 * zeta0) / np.cosh(b * phi) * np.exp(1j * phi0)
    # R: a few operations on O(1) numbers; the cubic root of the background
    # enters through homogeneous_state, which is shared
    assert float(jnp.max(jnp.abs(e - expected))) <= 16 * EPS * unit * 10


def test_soliton_ansatz_delay_moves_the_peak():
    r = ring(0.2)
    grid = r.grid(128)
    pump = pump_of(r, grid, 4.0, 6.0)
    e = kx.soliton_ansatz(r, grid, pump, delay=10 * grid.dt)
    assert int(jnp.argmax(jnp.abs(e))) == 74


def test_soliton_ansatz_refuses_bad_regimes():
    grid_r = ring(0.2)
    grid = grid_r.grid(32)
    normal = ring(-0.2)
    with pytest.raises(ValueError, match="anomalous"):
        kx.soliton_ansatz(normal, grid, pump_of(normal, grid, 4.0, 6.0))
    with pytest.raises(ValueError, match="floor"):
        kx.soliton_ansatz(grid_r, grid, pump_of(grid_r, grid, 4.0, 1.0))
    with pytest.raises(ValueError, match="zeta_0"):
        kx.soliton_ansatz(grid_r, grid, pump_of(grid_r, grid, -1.0, 6.0))


def test_l07_energy_balance(soliton):
    _, _, pump, _, s = soliton
    theta_p = THETA * float(pump.power)
    e = np.asarray(s.field)
    mode_power = np.asarray(s.mode_power)
    out = np.asarray(s.through_port)
    p = float(pump.power)
    balance = (
        p
        - np.mean(np.abs(out) ** 2)
        - ALPHA * LENGTH * mode_power.sum()
        - 2 * TPA * LENGTH * np.mean(np.abs(e) ** 4)
    )
    assert theta_p > 0
    # B: the balance is exact at an exact steady state, so it is bounded by the
    # Newton tolerance times the largest term (the pump power); 64 eps.
    assert abs(balance) / p <= 64 * EPS


def test_l08_the_solve_reports_success(soliton):
    _, _, _, _, s = soliton
    assert bool(s.success)
    assert float(s.residual) <= 64 * EPS
    assert 0 < int(s.iterations) <= 50
    # a drifting state: Raman and beta_3 move it
    assert float(s.drift) != 0.0
    assert float(s.drift) > 0  # red Raman and anomalous beta_3 slow the pattern


def test_l09_gmres_matches_the_dense_oracle(soliton):
    r, grid, pump, guess, s = soliton
    dense = st._steady_state(guess, r, grid, pump=pump, options=None, linear="dense")
    # R: the two linear solvers differ by round-off. Measured here: field 6.9e-16
    # relative to its peak (7 iterations each), drift 2.2e-14 relative (the drift
    # is 1.5e-5 and its absolute noise is a few units of 1e-19); bounds are 3 x.
    scale = float(jnp.max(jnp.abs(s.field)))
    assert float(jnp.max(jnp.abs(dense.field - s.field))) <= 3 * 6.9e-16 * scale
    assert abs(float(dense.drift) / float(s.drift) - 1) <= 3 * 2.2e-14


# --- gradients of the soliton: IFT against FD, Taylor tests, dense oracle ---

NAMES = ("beta2", "beta3", "gamma", "detuning", "power")
# the beta_3 direction is 100 times its value: a relative step of 1e-4 of the
# small beta_3 moves the state by less than the Newton noise
DIRECTION_SCALE = np.array([1.0, 100.0, 1.0, 1.0, 1.0])


def make_observables(grid, guess, linear="gmres"):
    r"""$(C,v)$ of the soliton as a function of $(\beta_2,\beta_3,\gamma,\delta,P)$."""

    def obs(theta):
        wg = kx.Waveguide(
            dispersion=jnp.stack([theta[0], theta[1]]),
            gamma=theta[2] * (1 + 1j * TPA),
            alpha=ALPHA,
            raman=kx.DampedOscillator(),
            shock_time=0.0,
            carrier_frequency=F0,
        )
        r = kx.Resonator(waveguide=wg, length=LENGTH, coupling=THETA, group_index=NG)
        pump = kx.Pump(power=theta[4], detuning=theta[3])
        s = st._steady_state(guess, r, grid, pump=pump, options=None, linear=linear)
        comb = jnp.sum(s.mode_power) - s.mode_power[0]
        return jnp.stack([comb, s.drift])

    return jax.jit(obs)


@pytest.fixture(scope="module")
def sensitivity(soliton):
    r, grid, pump, _, s = soliton
    theta = jnp.array(
        [
            float(r.waveguide.dispersion[0]),
            BETA3,
            1.0,
            float(pump.detuning),
            float(pump.power),
        ]
    )
    obs = make_observables(grid, s)
    return obs, theta, jax.jit(jax.jacfwd(obs))(theta)


def taylor_slope(obs, theta, jac, direction, observable, *, control=1.0):
    """Log-log slope of the Taylor remainder over eps = 1e-4 x 2^-i, i = 0..5."""
    base = obs(theta)[observable]
    slope = float(jac[observable] @ direction) * control
    eps = 1e-4 * 0.5 ** np.arange(6)
    rem = [
        abs(float(obs(theta + e * direction)[observable]) - float(base) - e * slope)
        for e in eps
    ]
    return np.polyfit(np.log(eps), np.log(rem), 1)[0]


def directions(theta):
    base = np.asarray(theta) * DIRECTION_SCALE
    each = [np.eye(5)[i] * base[i] for i in range(5)]
    return [*each, sum(each)]


@pytest.mark.parametrize("observable", [0, 1], ids=["comb_power", "drift"])
def test_l10_ift_gradients_pass_the_taylor_test(sensitivity, observable):
    obs, theta, jac = sensitivity
    for i, d in enumerate(directions(theta)):
        slope = taylor_slope(obs, theta, jac, jnp.asarray(d), observable)
        # T: second order, band [1.9, 2.1] (measured 1.993-2.006 by the plan)
        assert 1.9 <= slope <= 2.1, (i, slope)


def test_l10_a_wrong_gradient_fails_the_band(sensitivity):
    obs, theta, jac = sensitivity
    d = jnp.asarray(directions(theta)[-1])
    slope = taylor_slope(obs, theta, jac, d, 0, control=1 + 1e-3)
    # the remainder of a gradient off by 1e-3 is linear in eps for eps below
    # 2e-3 |g| / |H|, which the largest step 1e-4 already is
    assert not 1.9 <= slope <= 2.1, slope


def test_l11_ift_matches_central_differences(sensitivity):
    obs, theta, jac = sensitivity
    # FD error = c h^2 + kappa eps / h. Measured c = 12.6 (detuning) and 4e-3
    # (beta_3 on the drift), kappa eps = 4e-16 and 4e-15; at the chosen steps the
    # measured errors are 3.8e-10 and 4e-11; the bound is the plan's 3 x 1.3e-9.
    for observable, i, h in ((0, 3, 3e-6), (1, 1, 1e-4)):
        d = jnp.zeros(5).at[i].set(theta[i] * h)
        fd = (obs(theta + d)[observable] - obs(theta - d)[observable]) / (
            2 * h * theta[i]
        )
        assert abs(float(fd / jac[observable, i]) - 1) <= 4e-9, (NAMES[i], observable)


def test_forward_and_reverse_mode_agree(sensitivity):
    obs, theta, jac = sensitivity
    # compiled here only: the reverse-mode compile is as long as the forward one
    jac_rev = jax.jit(jax.jacrev(obs))(theta)
    # R: both are GMRES solves to 1e-14 of the same system; measured 2.3e-13
    # elementwise relative, bound 3 x
    rel = np.abs(np.asarray(jac - jac_rev)) / np.abs(np.asarray(jac))
    assert rel.max() <= 3 * 2.3e-13


def test_l09_gmres_gradient_matches_the_dense_oracle(soliton, sensitivity):
    _, grid, _, _, s = soliton
    _, theta, jac = sensitivity
    dense = jax.jit(jax.jacfwd(make_observables(grid, s, "dense")))(theta)
    rel = np.abs(np.asarray(dense - jac)) / np.abs(np.asarray(dense))
    # R: plan value 3 x 3e-13 (GMRES against LU)
    assert rel.max() <= 3 * 3e-13, rel.max()


@pytest.fixture(scope="module")
def hessians(sensitivity):
    """Hessian of :math:`(C, v)` in the four mode orders, scaled by the parameters."""
    obs, theta, _ = sensitivity
    scale = np.outer(theta, theta)
    modes = {
        "ff": (jax.jacfwd, jax.jacfwd),
        "fr": (jax.jacfwd, jax.jacrev),
        "rr": (jax.jacrev, jax.jacrev),
        "rf": (jax.jacrev, jax.jacfwd),
    }
    return {
        k: np.asarray(jax.jit(outer(inner(obs)))(theta)) * scale
        for k, (outer, inner) in modes.items()
    }


@pytest.mark.parametrize("order", ["ff", "rr", "rf"])
def test_second_derivative_modes_agree(hessians, order):
    ref = hessians["fr"]
    # R: the derivative solves are GMRES to 1e-14 of one system whose right-hand
    # side is scaled to unit norm; the worst of the three orders is 3.6e-15 (comb
    # power) and 6.1e-14 (drift) of the largest scaled entry, bound 3 x 6.1e-14
    err = np.abs(hessians[order] - ref).max(axis=(1, 2)) / np.abs(ref).max(axis=(1, 2))
    assert err.max() <= 3 * 6.1e-14, err


def test_second_derivative_matches_central_differences_of_the_gradient(
    sensitivity, hessians
):
    obs, theta, _ = sensitivity
    grad = jax.jit(jax.jacrev(obs))
    h = 1e-4
    fd = np.zeros((2, 5, 5))
    for i in range(5):
        d = jnp.zeros(5).at[i].set(theta[i] * h)
        fd[:, i, :] = (
            np.asarray(grad(theta + d) - grad(theta - d)) / (2 * h) * np.asarray(theta)
        )
    ref = hessians["fr"]
    # FD error = c h^2 + kappa eps / h. Measured at h = 1e-3, 1e-4, 1e-5:
    # 4.6e-5, 4.6e-7, 4.6e-9 of the largest entry (c = 46, round-off below it),
    # 4.8e-7 for the drift at 1e-4; bound 3 x 4.8e-7
    err = np.abs(fd - ref).max(axis=(1, 2)) / np.abs(ref).max(axis=(1, 2))
    assert err.max() <= 3 * 4.8e-7, err


# --- L12: the flat-state rule ---


# Compiled once per grid: run eagerly, the cubic's roots cost seconds of
# per-operation dispatch.
homogeneous = jax.jit(kx.homogeneous_state, static_argnums=1)


def flat_case():
    r = ring(0.02, gamma=1.0)
    grid = r.grid(64)
    pump = pump_of(r, grid, 1.0, 3.0)
    return r, grid, pump


def test_l12_a_noisy_guess_landing_on_a_flat_state_reports_no_drift():
    r, grid, pump = flat_case()
    flat = homogeneous(r, grid, pump)
    noise = (
        jax.random.normal(jax.random.PRNGKey(0), (64,)) * 1e-3 * jnp.abs(flat[0]) / 64
    )
    s = kx.steady_state(flat + noise, r, grid, pump=pump)
    assert bool(s.success)
    assert float(s.drift) == 0.0
    assert float(s.repetition_rate) == 1.0 / grid.time_window
    # R: the field is the cubic's root; round-off of a Newton solve at 64 eps
    assert float(jnp.max(jnp.abs(s.field - flat))) <= 3 * 64 * EPS * float(
        jnp.abs(flat[0])
    )

    def rho_newton(delta):
        p = pump.replace(detuning=delta)
        return kx.steady_state(flat + noise, r, grid, pump=p).intracavity_power

    def rho_cubic(delta):
        p = pump.replace(detuning=delta)
        return jnp.abs(homogeneous(r, grid, p)[0]) ** 2

    d = pump.detuning
    g_newton = jax.jvp(rho_newton, (d,), (jnp.ones(()),))[1]
    g_cubic = jax.jvp(rho_cubic, (d,), (jnp.ones(()),))[1]
    assert np.isfinite(float(g_newton))
    # R: two implicit derivatives of one root, each a few operations rounded;
    # measured 3.7e-15, x3
    assert abs(float(g_newton / g_cubic) - 1) <= 3 * 3.7e-15


# --- L13, L14: bin labelling and the repetition rate ---

KERR_SOLITON = dict(d2=0.72)


def repetition_rate_times_round_trip(r, eps_n, n=64):
    r"""$f_\mathrm{rep}t_R$ at $T_w=t_R(1+\varepsilon)$ with $\varepsilon N$ given."""
    grid = kx.Grid(n, T_R * (1 + eps_n / n), LAMBDA0)
    pump = pump_of(r, grid, 4.0, 6.0)
    s = kx.steady_state(kx.soliton_ansatz(r, grid, pump), r, grid, pump=pump)
    assert bool(s.success)
    return float(s.repetition_rate) * T_R


@pytest.mark.parametrize("eps_n", [0.0, 0.5, -0.5, 0.99])
def test_l13_kerr_repetition_rate_is_the_round_trip_rate(eps_n):
    f = repetition_rate_times_round_trip(ring(**KERR_SOLITON), eps_n)
    # R: measured one ulp by the plan; four epsilons
    assert abs(f - 1) <= 4 * EPS


def test_l14_raman_repetition_rate_depends_on_the_window_at_the_1e7_level():
    r = ring(**KERR_SOLITON, beta3=BETA3, raman=True)
    ref = repetition_rate_times_round_trip(r, 0.0)
    for eps_n in (0.5, -0.5, 0.99):
        rel = repetition_rate_times_round_trip(r, eps_n) / ref - 1
        # B: Raman and shock act at the grid's Omega, not the resonance's; the
        # plan measured 5.1e-8 (|eps N| = 0.5) and 1.0e-7 (0.99), bound 3e-7
        assert abs(rel) <= 3e-7, (eps_n, rel)


def test_the_window_boundary_is_one_over_n():
    r = ring(**KERR_SOLITON)
    with pytest.raises(ValueError, match=r"resonator\.grid"):
        repetition_rate_times_round_trip(r, 1.0)


# --- L4: the Jacobian spectrum of a flat state ---


def test_l04_flat_state_spectrum_is_the_modulation_instability_gain():
    r, grid, pump = flat_case()
    s = kx.steady_state(homogeneous(r, grid, pump), r, grid, pump=pump)
    f2, zeta0, d2 = 3.0, 1.0, 0.02
    rho = float(s.intracavity_power) * LENGTH / A_TOT  # Re gamma L / alpha_tot |E|^2
    mu = np.arange(-32, 32)
    arg = rho**2 - (zeta0 + d2 * mu**2 - 2 * rho) ** 2
    root = np.sqrt(arg.astype(complex))
    expected = np.concatenate([-1 + root, -1 - root])
    # eager: compiled, the Jacobian rounds differently, and the near-degenerate
    # pairs at the edge of the MI band move by 1.4e-11
    got = np.asarray(st._jacobian_spectrum(s))
    # each mu gives a pair; every eigenvalue of the real 2N Jacobian is found
    # among the closed-form values and vice versa (each pair (mu, -mu) is a
    # 2 x 2 complex system, whose real form doubles the spectrum)
    dist = np.abs(got[:, None] - expected[None, :]).min(axis=1)
    dist_rev = np.abs(expected[:, None] - got[None, :]).min(axis=1)
    # R: the plan's measured 9e-14 (N = 64), x3
    assert max(dist.max(), dist_rev.max()) <= 3 * 9e-14
    # the flat state is modulationally unstable inside the band (f > 1)
    assert got.real.max() > 0.5
    assert f2 > 1


# --- L19: vmap, jit and one eager iteration ---


def test_l19_vmap_over_detuning_matches_a_loop_and_flags_per_element():
    r = ring(0.2)
    grid = r.grid(64)
    base = pump_of(r, grid, 4.0, 6.0)
    # zeta_0 = 1 (the planned failing element) converges here, so the failing
    # element is zeta_0 = 3: a finite ansatz from which Newton itself
    # fails (residual 0.074 after 11 iterations), between two that
    # converge. At zeta_0 = 10 the ansatz does not exist (its guess is NaN),
    # which would test the guess, not the solver.
    zetas = jnp.array([1.0, 3.0, 4.0])
    opts = kx.SteadyStateOptions(throw=False)

    def solve(zeta):
        pump = base.replace(detuning=zeta * 2 * A_TOT / T_R / 2)
        guess = kx.soliton_ansatz(r, grid, pump)
        s = kx.steady_state(guess, r, grid, pump=pump, options=opts)
        return s.field, s.success, s.drift

    batched = jax.jit(jax.vmap(solve))(zetas)
    flags = [bool(x) for x in batched[1]]
    assert flags == [True, False, True]
    for i in (0, 2):
        f, ok, _ = jax.jit(solve)(zetas[i])
        assert bool(ok)
        # R: the same operations batched or not; the plan's 3 x 1.3e-15 rounded up
        assert float(jnp.max(jnp.abs(batched[0][i] - f))) <= 4e-15 * float(
            jnp.max(jnp.abs(f))
        )
    f, ok, _ = jax.jit(solve)(zetas[1])
    assert not bool(ok)
    assert bool(jnp.all(jnp.isfinite(f)))  # Newton held the last finite iterate


def test_l19_one_eager_iteration_matches_jit(small):
    r, grid, pump, guess = small
    one = kx.SteadyStateOptions(max_iterations=1, throw=False)
    jitted = kx.steady_state(guess, r, grid, pump=pump, options=one)
    with jax.disable_jit():
        eager = kx.steady_state(guess, r, grid, pump=pump, options=one)
    assert not bool(jitted.success)
    step = float(jnp.max(jnp.abs(jitted.field - guess)))
    # R: eager and compiled XLA round the residual's terms differently, eps of
    # their size, and the Newton step carries that as eps times the step times
    # an amplification (the componentwise conditioning of the step on those
    # terms). Measured 964 here (3.4e-13 for a step of 1.57), and 742-2170 on
    # Kerr and Raman + beta_3 + TPA rings at N = 16-64, inside the x3 margin of
    # one constant; the 2-norm condition number of the Jacobian (64-1092 on the same
    # rings, growing with the highest mode's dispersion) does not set it. The
    # bound is 3 x 1e3 eps step.
    diff = float(jnp.max(jnp.abs(eager.field - jitted.field)))
    assert diff <= 3 * 1e3 * EPS * step, (diff, step)


# --- continuation and pytrees ---


def test_a_converged_state_as_guess_needs_no_iteration(soliton):
    r, grid, pump, _, s = soliton
    again = kx.steady_state(s, r, grid, pump=pump)
    assert int(again.iterations) == 0
    assert abs(float(again.drift) / float(s.drift) - 1) <= 1e-12


def test_continuation_in_detuning_seeds_from_the_previous_state(soliton):
    r, grid, pump, guess, s = soliton
    nxt = pump.replace(detuning=pump.detuning * 1.02)
    cold = kx.steady_state(guess, r, grid, pump=nxt)
    warm = kx.steady_state(s, r, grid, pump=nxt)
    assert bool(warm.success)
    assert int(warm.iterations) <= int(cold.iterations)
    assert abs(float(warm.drift) / float(cold.drift) - 1) <= 1e-10


def test_steady_state_is_a_pytree_through_jit(soliton):
    r, grid, pump, guess, s = soliton
    out = jax.jit(lambda g: kx.steady_state(g, r, grid, pump=pump))(guess)
    assert isinstance(out, kx.SteadyState)
    assert out.field.shape == (128,)
    assert abs(float(out.drift) / float(s.drift) - 1) <= 1e-12


# --- L21: failures ---


@pytest.fixture(scope="module")
def small():
    r = ring(0.72)
    grid = r.grid(32)
    pump = pump_of(r, grid, 4.0, 6.0)
    return r, grid, pump, kx.soliton_ansatz(r, grid, pump)


FAIL = kx.SteadyStateOptions(max_iterations=3, throw=False)


def test_l21_budget_failure_raises_with_the_remedy(small):
    r, grid, pump, guess = small
    with pytest.raises(kx.SteadyStateError, match="max_iterations=3"):
        kx.steady_state(guess, r, grid, pump=pump, options=FAIL.replace(throw=True))


def test_l21_failure_returns_flags_without_throw(small):
    r, grid, pump, guess = small
    s = kx.steady_state(guess, r, grid, pump=pump, options=FAIL)
    assert not bool(s.success)
    assert int(s.iterations) == 3
    assert bool(jnp.all(jnp.isfinite(s.field)))
    # documented: a budget failure holds the last finite iterate, so the drift
    # and the repetition rate are finite
    assert np.isfinite(float(s.repetition_rate))


def test_l21_traced_failure_raises_from_a_callback(small):
    r, grid, pump, guess = small

    @jax.jit
    def run(g):
        return kx.steady_state(
            g, r, grid, pump=pump, options=FAIL.replace(throw=True)
        ).field

    with pytest.raises(jax.errors.JaxRuntimeError, match="max_iterations=3"):
        run(guess).block_until_ready()


def test_l21_a_failed_solve_has_a_nan_gradient(small):
    r, grid, pump, guess = small

    def comb(power):
        s = kx.steady_state(
            guess, r, grid, pump=pump.replace(power=power), options=FAIL
        )
        return jnp.sum(s.mode_power)

    assert np.isnan(float(jax.grad(comb)(pump.power)))


def test_l21_a_non_finite_guess_is_a_failure_not_a_hang(small):
    r, grid, pump, _ = small
    bad = jnp.full(32, jnp.nan, dtype=complex)
    s = kx.steady_state(bad, r, grid, pump=pump, options=FAIL)
    assert not bool(s.success)
    with pytest.raises(kx.SteadyStateError, match="non-finite"):
        kx.steady_state(bad, r, grid, pump=pump, options=FAIL.replace(throw=True))


def test_public_names_are_exported():
    for name in (
        "SteadyState",
        "SteadyStateError",
        "SteadyStateOptions",
        "soliton_ansatz",
        "steady_state",
    ):
        assert name in kx.__all__
        assert hasattr(kx, name)


# --- L21: the derivative solves report non-convergence ---


def power_gradients(s, r, grid, pump):
    """Forward and reverse derivatives of the drift and the comb power in the power."""

    def obs(p):
        t = kx.steady_state(s, r, grid, pump=pump.replace(power=p))
        return jnp.stack([jnp.sum(t.mode_power), t.drift])

    return jax.jacfwd(obs)(pump.power), jax.jacrev(obs)(pump.power)


def test_l21_derivative_solves_that_converge_are_finite(soliton):
    r, grid, pump, _, s = soliton
    fwd, rev = power_gradients(s, r, grid, pump)
    assert np.all(np.isfinite(np.asarray(fwd)))
    assert np.all(np.isfinite(np.asarray(rev)))


def test_l21_a_stalled_derivative_solve_has_a_nan_gradient(soliton, monkeypatch):
    r, grid, pump, _, s = soliton
    # two Krylov vectors in one cycle cannot reach the derivative tolerance
    monkeypatch.setattr(st, "_RESTARTS", 1)
    monkeypatch.setattr(st, "_RESTART", 2)
    jax.clear_caches()
    try:
        fwd, rev = power_gradients(s, r, grid, pump)
    finally:
        monkeypatch.undo()
        jax.clear_caches()
    assert np.all(np.isnan(np.asarray(fwd)))
    assert np.all(np.isnan(np.asarray(rev)))
