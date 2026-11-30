"""The resonator, its pump and detuning scan, the initial fields and the grid checks."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c, hbar

import kerrax as kx
from kerrax import _resonator as rs

EPS = np.finfo(np.float64).eps

# Central finite difference at relative step h. Its relative error is
# c h^2 (truncation) + kappa EPS / h (round-off), kappa = |J| / |x J'| of the leaf.
# Measured on the f = sqrt(6), zeta_0 = 4 state: c = 3.4 (coupling), 22 (power),
# 23 (length), 81 (detuning), and the round-off prefactor is 0.5-1 EPS kappa / h.
# The bound is 3 x (81 h^2 + kappa EPS / h), kappa measured per leaf.
FD_STEP = 3e-6


def assert_matches_central_difference(fn, x, grad, name):
    h = FD_STEP * x
    fd = (float(fn(x + h)) - float(fn(x - h))) / (2 * h)
    kappa = abs(float(fn(x))) / abs(x * grad)
    tol = 3 * (81 * FD_STEP**2 + kappa * EPS / FD_STEP)
    assert abs(grad / fd - 1) <= tol, (name, abs(grad / fd - 1), tol)


LAMBDA0 = 1550e-9
F0 = c / LAMBDA0
W0 = 2 * math.pi * F0
NG = 2.1
BETA2 = -60e-27
LENGTH = 2 * math.pi * 100e-6
QI = 2e6
ALPHA = W0 / QI * NG / c  # intrinsic power attenuation, 1/m
THETA = ALPHA * LENGTH  # critical coupling


def taylor_guide(gamma=1.0):
    return kx.Waveguide(
        dispersion=[BETA2], gamma=gamma, alpha=ALPHA, carrier_frequency=F0
    )


def ring(gamma=1.0, **changes):
    args = dict(waveguide=taylor_guide(gamma), length=LENGTH, coupling=THETA)
    args.update(group_index=NG)
    args.update(changes)
    return kx.Resonator(**args)


def table_guide(lo=0.9, hi=1.1, gamma=1.0):
    """beta(omega) = n(omega) omega / c with n linear: the spline is exact."""
    om = np.linspace(W0 * lo, W0 * hi, 401)
    n0 = 1.8
    dn = (NG - n0) / W0  # n_g = n + omega dn/domega at omega_0
    beta = (n0 + dn * (om - W0)) * om / c
    return kx.Waveguide(
        dispersion=kx.Tabulated(om, beta),
        gamma=gamma,
        alpha=ALPHA,
        carrier_frequency=F0,
    )


# --- round trip ---


def test_round_trip_time_taylor_is_length_group_index_over_c():
    r = ring()
    tr = float(rs._round_trip_time(r, W0))
    assert abs(tr / (LENGTH * NG / c) - 1) <= 4 * EPS  # R: one product and one quotient


def test_round_trip_time_table_matches_taylor_route():
    tr_t = float(rs._round_trip_time(ring(), W0))
    r_tab = kx.Resonator(waveguide=table_guide(), length=LENGTH, coupling=THETA)
    tr_b = float(rs._round_trip_time(r_tab, W0))
    # M: the table is exactly quadratic in omega, so the spline slope is exact up
    # to round-off in the tridiagonal solve; measured 5e-14 (x3).
    assert abs(tr_b / tr_t - 1) <= 3 * 5e-14


def test_grid_has_one_bin_per_resonance_at_the_carrier():
    r = ring()
    g = r.grid(128)
    assert g.n_points == 128
    assert abs(g.time_window / (LENGTH * NG / c) - 1) <= 4 * EPS
    assert abs(g.carrier_frequency / F0 - 1) <= 4 * EPS
    assert r.grid(128, carrier_frequency=F0) == g


def test_l21_grid_without_any_carrier_is_refused():
    wg = kx.Waveguide(dispersion=[BETA2], gamma=1.0)
    r = kx.Resonator(waveguide=wg, length=LENGTH, coupling=THETA, group_index=NG)
    with pytest.raises(ValueError, match="carrier"):
        r.grid(64)
    assert r.grid(64, carrier_frequency=F0).carrier_frequency == pytest.approx(F0)


def test_l21_grid_of_a_traced_resonator_is_refused():
    def f(length):
        return ring(length=length).grid(64).time_window

    with pytest.raises(TypeError, match="static"):
        jax.jit(f)(LENGTH)


# --- validation errors ---


@pytest.mark.parametrize(
    ("changes", "exc", "text"),
    [
        ({"length": 0.0}, ValueError, "length"),
        ({"length": -1e-3}, ValueError, "length"),
        ({"length": float("inf")}, ValueError, "length"),
        ({"coupling": 0.0}, ValueError, "coupling"),
        ({"coupling": -0.1}, ValueError, "coupling"),
        ({"coupling": 1.0}, ValueError, "coupling"),
        ({"coupling": 1.5}, ValueError, "coupling"),
        ({"group_index": 0.0}, ValueError, "group_index"),
        ({"group_index": None}, ValueError, "group_index"),
        ({"waveguide": "guide"}, TypeError, "Waveguide"),
        ({"length": 1.0j}, TypeError, "real"),
        ({"coupling": [0.1, 0.2]}, ValueError, "scalar"),
    ],
)
def test_l21_resonator_refuses_bad_values(changes, exc, text):
    with pytest.raises(exc, match=text):
        ring(**changes)


def test_l21_tabulated_coupling_is_refused_with_a_reason():
    tab = kx.Tabulated(np.linspace(W0 * 0.9, W0 * 1.1, 8), np.full(8, THETA))
    with pytest.raises(
        TypeError, match="frequency-dependent coupling is not supported"
    ):
        ring(coupling=tab)


def test_l21_table_dispersion_refuses_a_group_index_with_the_remedy():
    with pytest.raises(ValueError, match="drop group_index"):
        kx.Resonator(
            waveguide=table_guide(), length=LENGTH, coupling=THETA, group_index=NG
        )
    with pytest.raises(ValueError, match="group_index"):
        ring(group_index=None)


def test_resonator_is_frozen_keyword_only_and_replaceable():
    r = ring()
    with pytest.raises(TypeError):
        kx.Resonator(taylor_guide(), LENGTH, THETA, NG)  # ty: ignore[missing-argument, too-many-positional-arguments]
    with pytest.raises(AttributeError):
        r.length = 1.0  # ty: ignore[invalid-assignment]
    r2 = r.replace(coupling=0.5 * THETA)
    assert float(r2.coupling) == 0.5 * THETA
    assert float(r2.length) == LENGTH
    with pytest.raises(ValueError, match="coupling"):
        r.replace(coupling=2.0)


def test_resonator_repr_is_physical():
    text = repr(ring())
    assert "µm" in text
    assert "ps" in text
    assert "GHz" in text
    assert "e-0" not in text.split("waveguide")[0]


def test_resonator_repr_of_a_table_resonator_has_the_round_trip_time_and_fsr():
    r_tab = kx.Resonator(waveguide=table_guide(), length=LENGTH, coupling=THETA)
    text = repr(r_tab)
    tr = float(rs._round_trip_time(r_tab, W0))
    assert f"round_trip_time={tr * 1e12:.6g} ps" in text
    assert f"free_spectral_range={1e-9 / tr:.6g} GHz" in text
    assert "group_index" not in text


def test_l21_pump_refuses_negative_power_and_bad_detuning():
    kx.Pump(power=0.0, detuning=1e9)  # a cold-cavity ring-down is allowed
    with pytest.raises(ValueError, match="power"):
        kx.Pump(power=-1e-3, detuning=0.0)
    with pytest.raises(ValueError, match="scalar"):
        kx.Pump(power=1e-3, detuning=[1.0, 2.0])
    with pytest.raises(TypeError, match="real"):
        kx.Pump(power=1e-3j, detuning=0.0)


def test_l21_detuning_scan_refuses_bad_knots():
    kx.DetuningScan(t=[0.0, 1e-6, 1e-6, 2e-6], detuning=[0.0, 1.0, 2.0, 3.0])  # a jump
    kx.DetuningScan(t=[0.0], detuning=[5.0])
    with pytest.raises(ValueError, match="non-decreasing"):
        kx.DetuningScan(t=[0.0, 2e-6, 1e-6], detuning=[0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        kx.DetuningScan(t=[0.0, float("nan")], detuning=[0.0, 1.0])
    with pytest.raises(ValueError, match="same shape"):
        kx.DetuningScan(t=[0.0, 1e-6], detuning=[0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="shape"):
        kx.DetuningScan(t=[], detuning=[])
    pump = kx.Pump(
        power=1e-3, detuning=kx.DetuningScan(t=[0.0, 1.0], detuning=[0.0, 1.0])
    )
    assert isinstance(pump.detuning, kx.DetuningScan)


def test_traced_scan_knots_are_not_checked():
    def f(t1):
        scan = kx.DetuningScan(t=jnp.stack([0.0 * t1, t1]), detuning=[0.0, 1.0])
        return jnp.sum(scan.t)

    assert (
        float(jax.jit(f)(-1.0)) == -1.0
    )  # a decreasing traced knot passes construction


# --- normalised numbers ---


def test_normalised_round_trip_and_definitions():
    r = ring(gamma=1.0 + 0.05j)
    g = r.grid(64)
    pump = kx.Pump.from_normalised(
        r, g, normalised_pump=math.sqrt(6.0), normalised_detuning=4.0
    )
    f, zeta = pump.normalised(r, g)
    assert f.shape == ()
    assert zeta.shape == ()
    # R: two quotients and a square root back
    assert abs(float(f) / math.sqrt(6.0) - 1) <= 16 * EPS
    assert abs(float(zeta) / 4.0 - 1) <= 16 * EPS
    # independent definitions: kappa = 2 alpha_tot / t_R, and P at f = 1 is the
    # threshold power alpha_tot^3 / (Re gamma L theta)
    tr = LENGTH * NG / c
    a_tot = (ALPHA * LENGTH + THETA) / 2
    kappa = 2 * a_tot / tr
    assert abs(float(pump.detuning) / (4.0 * kappa / 2) - 1) <= 16 * EPS
    p_th = a_tot**3 / (1.0 * LENGTH * THETA)
    assert abs(float(pump.power) / (6.0 * p_th) - 1) <= 16 * EPS


def test_l21_normalised_of_a_scan_is_refused():
    r = ring()
    g = r.grid(64)
    scan = kx.DetuningScan(t=[0.0, 1.0], detuning=[0.0, 1.0])
    with pytest.raises(ValueError, match="DetuningScan"):
        kx.Pump(power=1e-3, detuning=scan).normalised(r, g)


# --- homogeneous state ---


def flat_residual(r, pump, field):
    """|stationary LLE residual| / drive of a flat field (the equation itself)."""
    tr = LENGTH * NG / c
    gam = r.waveguide.gamma
    a_tot = (ALPHA * LENGTH + THETA) / 2
    d0 = tr * pump.detuning
    drive = jnp.sqrt(THETA * pump.power)
    res = (
        (-a_tot - 1j * d0) * field
        + 1j * gam * LENGTH * jnp.abs(field) ** 2 * field
        + drive
    )
    return jnp.abs(res) / drive


def normalised_cubic_residual(r, g, pump, field):
    """rho [1 + (zeta - rho)^2] - f^2 over f^2, in the glossary's normalised units."""
    a_tot = (ALPHA * LENGTH + THETA) / 2
    f, zeta = pump.normalised(r, g)
    rho = jnp.real(r.waveguide.gamma) * LENGTH * jnp.abs(field) ** 2 / a_tot
    return (rho * (1 + (zeta - rho) ** 2) - f**2) / f**2


BRANCH_CASES = [
    (f2, zeta, tpa)
    for f2 in (0.5, 3.0, 6.0)
    for zeta in (-1.0, 1.0, 3.0, 4.0)
    for tpa in (0.0, 0.05)
]


@pytest.mark.parametrize(("f2", "zeta", "tpa"), BRANCH_CASES)
def test_l01_homogeneous_state_solves_the_cubic(f2, zeta, tpa):
    r = ring(gamma=1.0 + 1.0j * tpa)
    g = r.grid(64)
    pump = kx.Pump.from_normalised(
        r, g, normalised_pump=math.sqrt(f2), normalised_detuning=zeta
    )
    fields = {
        b: kx.homogeneous_state(r, g, pump, branch=b)
        for b in ("lower", "middle", "upper")
    }
    finite = 0
    for b, field in fields.items():
        assert field.shape == (64,)
        assert field.dtype == jnp.complex128
        if not bool(jnp.isfinite(field[0])):
            assert b == "middle"
            continue
        # a flat field: every grid point equal
        assert float(jnp.max(jnp.abs(field - field[0]))) == 0.0
        finite += 1
        if tpa == 0.0:
            res = float(jnp.abs(normalised_cubic_residual(r, g, pump, field[0])))
        else:
            res = float(flat_residual(r, pump, field[0]))
        # R: a polished root in 3-4 operations; measured worst case 5.3e-15 (no
        # TPA) and 5.2e-15 (TPA), so the tolerance is 3 x 5.3e-15
        assert res <= 1.6e-14, (b, res)
    assert finite in (2, 3)
    # outside bistability lower and upper are the same root and the middle is NaN
    if finite == 2:
        assert complex(fields["lower"][0]) == complex(fields["upper"][0])


@pytest.mark.parametrize("zeta", [2.5, 4.0])
def test_l02_branch_count_follows_the_bistable_range(zeta):
    r = ring()
    g = r.grid(64)
    rho_p = (2 * zeta + math.sqrt(zeta**2 - 3)) / 3
    rho_m = (2 * zeta - math.sqrt(zeta**2 - 3)) / 3
    edge = lambda rho: rho * (1 + (zeta - rho) ** 2)  # noqa: E731  closed form
    lo, hi = sorted((edge(rho_p), edge(rho_m)))
    # the cubic's slope vanishes at rho_pm: rho_pm are the turning points
    for rho in (rho_p, rho_m):
        assert abs(3 * rho**2 - 4 * zeta * rho + zeta**2 + 1) <= 6e-15 * (zeta**2 + 1)

    def count(f2):
        pump = kx.Pump.from_normalised(
            r, g, normalised_pump=math.sqrt(f2), normalised_detuning=zeta
        )
        out = [
            kx.homogeneous_state(r, g, pump, branch=b)[0]
            for b in ("lower", "middle", "upper")
        ]
        return int(sum(bool(jnp.isfinite(x)) for x in out)), out, pump

    # margins 1e-3 relative: the imaginary part of the merging pair is ~sqrt(1e-3)
    # of the root, far above the real-root threshold 1e-8 and far below 1
    assert count(lo * (1 - 1e-3))[0] == 2
    assert count(0.5 * (lo + hi))[0] == 3
    assert count(hi * (1 + 1e-3))[0] == 2
    # inside: the three branches are ordered
    _, out, _ = count(0.5 * (lo + hi))
    p = [abs(complex(x)) ** 2 for x in out]
    assert p[0] < p[1] < p[2]


def hom_power(r, pump, g):
    return jnp.abs(kx.homogeneous_state(r, g, pump)[0]) ** 2


def test_l03_homogeneous_state_gradients():
    r = ring(gamma=1.0 + 0.05j)
    g = r.grid(64)
    pump = kx.Pump.from_normalised(
        r, g, normalised_pump=math.sqrt(6.0), normalised_detuning=4.0
    )

    def wrt_power(x):
        return hom_power(r, pump.replace(power=x), g)

    def wrt_detuning(x):
        return hom_power(r, pump.replace(detuning=x), g)

    def wrt_gamma(x):
        return hom_power(
            r.replace(waveguide=r.waveguide.replace(gamma=x + 0.05j)), pump, g
        )

    cases = {
        "power": (wrt_power, pump.power),
        "detuning": (wrt_detuning, pump.detuning),
        "gamma": (wrt_gamma, jnp.asarray(1.0)),
    }
    for name, (fn, x0) in cases.items():
        x = float(x0)
        grad = float(jax.grad(fn)(x))
        assert_matches_central_difference(fn, x, grad, name)
        # T: Taylor remainder falls as eps^2; eps = 1e-3 x 2^-i
        eps = 1e-3 * x * 0.5 ** np.arange(5)
        rem = np.array([abs(float(fn(x + e)) - float(fn(x)) - e * grad) for e in eps])
        slope = np.polyfit(np.log(eps), np.log(rem), 1)[0]
        assert 1.9 <= slope <= 2.1, (name, slope)


# --- vacuum noise ---


def test_vacuum_noise_is_half_a_photon_per_mode():
    r = ring()
    g = r.grid(256)
    e = kx.vacuum_noise(r, g, key=jax.random.key(3))
    assert e.shape == (256,)
    assert e.dtype == jnp.complex128
    tr = LENGTH * NG / c
    spectrum = jnp.fft.ifft(e)  # the internal convention: spectrum = ifft(field)
    photons = jnp.abs(spectrum) ** 2 * tr / (hbar * jnp.asarray(g.omega))
    # R: fft then ifft of N points, a few eps log N per mode; mean over modes
    assert abs(float(jnp.mean(photons)) - 0.5) <= 1e-14
    assert float(jnp.max(jnp.abs(photons - 0.5))) <= 1e-14


def test_vacuum_noise_is_deterministic_per_key_and_random_across_keys():
    r = ring()
    g = r.grid(64)
    a = kx.vacuum_noise(r, g, key=jax.random.key(0))
    b = kx.vacuum_noise(r, g, key=jax.random.key(0))
    other = kx.vacuum_noise(r, g, key=jax.random.key(1))
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert float(jnp.max(jnp.abs(a - other))) > 0.0
    phases = np.angle(np.asarray(jnp.fft.ifft(a)))
    assert 0.5 < np.std(phases) < 2.5  # uniform phases: std pi/sqrt(3) = 1.81


# --- jit, grad, vmap ---


def scalar(r, pump, g):
    e = kx.homogeneous_state(r, g, pump)[0]
    return jnp.abs(e) ** 2


def test_gradients_reach_every_leaf_and_match_finite_differences():
    r = ring(gamma=1.0 + 0.05j)
    g = r.grid(64)
    pump = kx.Pump.from_normalised(
        r, g, normalised_pump=math.sqrt(6.0), normalised_detuning=4.0
    )
    gr, gp = jax.jit(jax.grad(scalar, argnums=(0, 1)), static_argnums=2)(r, pump, g)
    cases = {
        "length": (lambda x: scalar(r.replace(length=x), pump, g), r.length, gr.length),
        "coupling": (
            lambda x: scalar(r.replace(coupling=x), pump, g),
            r.coupling,
            gr.coupling,
        ),
        "group_index": (
            lambda x: scalar(r.replace(group_index=x), pump, g),
            r.group_index,
            gr.group_index,
        ),
        "gamma": (
            lambda x: scalar(
                r.replace(waveguide=r.waveguide.replace(gamma=x + 0.05j)), pump, g
            ),
            jnp.asarray(1.0),
            jnp.real(gr.waveguide.gamma),
        ),
        "power": (lambda x: scalar(r, pump.replace(power=x), g), pump.power, gp.power),
        "detuning": (
            lambda x: scalar(r, pump.replace(detuning=x), g),
            pump.detuning,
            gp.detuning,
        ),
    }
    for name, (fn, x0, grad0) in cases.items():
        x, grad = float(x0), float(grad0)
        assert grad != 0.0, name
        assert math.isfinite(grad), name
        assert_matches_central_difference(fn, x, grad, name)


def test_vmap_over_length_and_power_matches_a_loop():
    r = ring()
    g = r.grid(64)
    pump = kx.Pump.from_normalised(
        r, g, normalised_pump=math.sqrt(3.0), normalised_detuning=1.0
    )
    lengths = LENGTH * jnp.linspace(0.99, 1.01, 5)
    batch = jax.vmap(lambda x: scalar(r.replace(length=x), pump, g))(lengths)
    loop = jnp.stack([scalar(r.replace(length=x), pump, g) for x in lengths])
    # R: the same operations batched; a few eps relative
    assert float(jnp.max(jnp.abs(batch / loop - 1))) <= 16 * EPS
    powers = pump.power * jnp.linspace(0.5, 1.5, 4)
    batch = jax.vmap(lambda p: scalar(r, pump.replace(power=p), g))(powers)
    loop = jnp.stack([scalar(r, pump.replace(power=p), g) for p in powers])
    assert float(jnp.max(jnp.abs(batch / loop - 1))) <= 16 * EPS


def test_a_resonator_and_a_pump_are_pytrees_through_jit():
    r = ring()
    g = r.grid(64)
    pump = kx.Pump(
        power=1e-3, detuning=kx.DetuningScan(t=[0.0, 1.0], detuning=[0.0, 1.0])
    )
    leaves_r = jax.tree_util.tree_leaves(r)
    assert len(leaves_r) >= 4
    assert len(jax.tree_util.tree_leaves(pump)) == 3
    out = jax.jit(lambda rr, pp: rr.length + pp.power)(r, pump)
    assert float(out) == LENGTH + 1e-3
    assert (
        float(
            jax.jit(scalar, static_argnums=2)(r, kx.Pump(power=1e-3, detuning=1e9), g)
        )
        > 0
    )


# --- grid checks errors ---


def test_bin_labelling_boundary_is_one_over_n():
    r = ring()
    n = 64
    tr = LENGTH * NG / c
    for eps_n, ok in (
        (0.0, True),
        (-0.99, True),
        (0.99, True),
        (1.0, False),
        (-1.0, False),
        (3.0, False),
    ):
        g = kx.Grid.from_frequency(n, tr * (1 + eps_n / n), F0)
        if ok:
            rs._check_resonator_grid(r, g)
        else:
            with pytest.raises(ValueError, match=r"resonator\.grid\(n_modes\)"):
                rs._check_resonator_grid(r, g)


def test_traced_resonator_skips_the_concrete_checks():
    n = 64
    g = kx.Grid.from_frequency(
        n, 2 * LENGTH * NG / c, F0
    )  # mislabelled for the nominal ring

    @jax.jit
    def f(length):
        rs._check_resonator_grid(ring(length=length), g)
        return length

    assert float(f(LENGTH)) == LENGTH


def test_l21_field_shape_is_checked():
    r = ring()
    g = r.grid(64)
    rs._check_resonator_grid(r, g, jnp.zeros(64, complex))
    with pytest.raises(ValueError, match=r"\(64,\)"):
        rs._check_resonator_grid(r, g, jnp.zeros((2, 64), complex))
    with pytest.raises(ValueError, match=r"\(64,\)"):
        rs._check_resonator_grid(r, g, jnp.zeros(32, complex))


def test_l21_waveguide_carrier_check_is_applied():
    r = ring()
    g = kx.Grid.from_frequency(64, LENGTH * NG / c, 1.001 * F0)
    with pytest.raises(ValueError, match="carrier"):
        rs._check_resonator_grid(r, g)


def test_l21_table_band_is_checked_beyond_half_a_mode_spacing():
    n = 64
    tr = LENGTH * NG / c
    half = math.pi / tr
    omega_max = W0 + 2 * math.pi * (n // 2 - 1) / tr  # highest bin, mu = N/2 - 1
    hi_ok = omega_max - 0.9 * half
    hi_bad = omega_max - 1.1 * half
    for hi, ok in ((hi_ok, True), (hi_bad, False)):
        guide = table_guide(lo=0.9, hi=hi / W0)
        r = kx.Resonator(waveguide=guide, length=LENGTH, coupling=THETA)
        if ok:
            g = r.grid(n)
            rs._check_resonator_grid(r, g)
        else:
            with pytest.raises(ValueError, match="fewer modes or a wider table"):
                r.grid(n)
            g = kx.Grid.from_frequency(n, tr, F0)
            with pytest.raises(ValueError, match="fewer modes or a wider table"):
                rs._check_resonator_grid(r, g)


# --- helpers for later stages ---


def test_private_numbers_follow_the_glossary():
    r = ring()
    g = r.grid(64)
    tr = LENGTH * NG / c
    a_tot = (ALPHA * LENGTH + THETA) / 2
    assert abs(float(rs._alpha_at_carrier(r, g)) / ALPHA - 1) <= 2 * EPS
    assert abs(float(rs._alpha_tot(r, g)) / a_tot - 1) <= 4 * EPS
    assert abs(float(rs._kappa(r, g)) / (2 * a_tot / tr) - 1) <= 8 * EPS
    assert abs(float(rs._delta0(r, g, 1e9)) / (tr * 1e9) - 1) <= 4 * EPS


def test_public_names_are_exported():
    for name in (
        "DetuningScan",
        "Pump",
        "Resonator",
        "homogeneous_state",
        "vacuum_noise",
    ):
        assert name in kx.__all__
        assert hasattr(kx, name)
