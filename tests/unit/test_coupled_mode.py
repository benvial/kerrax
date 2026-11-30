"""Coupled-mode numbers in and out, and the gfem bent-ring table."""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c, hbar

import kerrax as kx

EPS = np.finfo(np.float64).eps

# The SiN ring of the docs: R = 100 um, n_g = 2.1, Q_i = 2e6, critical coupling.
F0 = c / 1550e-9
W0 = 2 * math.pi * F0
LENGTH = 2 * math.pi * 100e-6
NG = 2.1
T_R = NG * LENGTH / c
D1 = 2 * math.pi / T_R
BETA = np.array([-60e-27, 0.3e-39, -2e-54])  # beta_2, beta_3, beta_4 in s^k/m
DK = np.array(
    [-LENGTH * b * D1 ** (k + 2) / T_R for k, b in enumerate(BETA)]
)  # D_2, D_3, D_4
G0 = hbar * W0 * 1.0 * LENGTH / T_R**2  # gamma = 1 /(W m)
KAPPA_0 = W0 / 2e6
KAPPA_EX = KAPPA_0
N = 512
MU = np.fft.fftfreq(N, 1 / N)


def dint_taylor(mu, dk=DK):
    """The Taylor series of D_int, written out term by term (independent of kerrax)."""
    return sum(d * mu ** (k + 2) / math.factorial(k + 2) for k, d in enumerate(dk))


def taylor_ring(length=LENGTH, **changes):
    args = dict(
        carrier_frequency=F0,
        d1=D1,
        g0=G0,
        intrinsic_linewidth=KAPPA_0,
        external_linewidth=KAPPA_EX,
        length=length,
        dispersion=DK,
    )
    args.update(changes)
    return kx.Resonator.from_coupled_mode(**args)


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def test_l20_public_name_and_surface():
    assert "CoupledModeParameters" in kx.__all__
    ring = taylor_ring()
    p = ring.coupled_mode_parameters(ring.grid(16))
    assert isinstance(p, kx.CoupledModeParameters)
    assert p.mode_index.tolist() == np.fft.fftfreq(16, 1 / 16).astype(int).tolist()
    # R: measured relative error 0 on both (a division and a copy); bound the
    # floor of 3 eps
    assert p.free_spectral_range == pytest.approx(D1 / (2 * math.pi), rel=3 * EPS)
    assert p.carrier_frequency == pytest.approx(F0, rel=3 * EPS)
    assert jax.tree_util.tree_leaves(p)  # a pytree


def test_l20_taylor_numbers_to_resonator_to_numbers():
    ring = taylor_ring()
    # The rescaling of the equation, against the physical SiN ring.
    assert float(ring.group_index) == pytest.approx(NG, rel=4 * EPS)
    assert rel(ring.waveguide.dispersion, BETA) <= 1.6e-15
    assert float(ring.waveguide.gamma) == pytest.approx(1.0, rel=1.6e-15)
    assert float(ring.coupling) == pytest.approx(KAPPA_EX * T_R, rel=4 * EPS)
    p = ring.coupled_mode_parameters(ring.grid(N))
    # Round trip of a bijection made of a few flops: measured relative error 0 on
    # each of the seven values below; bound the floor of 3 eps.
    assert float(p.d1) == pytest.approx(D1, rel=3 * EPS)
    assert float(p.d2) == pytest.approx(DK[0], rel=3 * EPS)
    assert float(p.g0.real) == pytest.approx(G0, rel=3 * EPS)
    assert float(p.intrinsic_linewidth) == pytest.approx(KAPPA_0, rel=3 * EPS)
    assert float(p.external_linewidth) == pytest.approx(KAPPA_EX, rel=3 * EPS)
    assert float(p.linewidth) == pytest.approx(KAPPA_0 + KAPPA_EX, rel=3 * EPS)
    assert float(p.round_trip_time) == pytest.approx(T_R, rel=3 * EPS)
    # D_int is the Taylor series at omega_0 + mu D_1, written out independently.
    assert rel(p.integrated_dispersion, dint_taylor(MU)) <= 1.6e-15


def test_l20_mode_coefficient_is_the_coupled_mode_one():
    # c_mu = [-theta/2 + L D(Omega) + i (t_R - T_w) Omega] / t_R must be
    # -kappa/2 - i D_int(mu) once T_w = t_R: the equation is the coupled-mode model.
    ring = taylor_ring()
    grid = ring.grid(N)
    coeff = (
        -ring.coupling / 2 + ring.length * ring.waveguide.linear_operator(grid)
    ) / T_R
    want = -(KAPPA_0 + KAPPA_EX) / 2 - 1j * dint_taylor(MU)
    assert rel(coeff, want) <= 1.6e-15  # 3 x 5.4e-16


def test_l20_length_is_free():
    # At fixed numbers the equation does not depend on L.
    base = taylor_ring()
    pb = base.coupled_mode_parameters(base.grid(N))
    for factor in (1 / 7, 3):
        ring = taylor_ring(length=factor * LENGTH)
        p = ring.coupled_mode_parameters(ring.grid(N))
        assert rel(p.integrated_dispersion, pb.integrated_dispersion) <= 1.3e-15
        for name in ("d1", "d2", "g0", "linewidth", "round_trip_time"):
            assert float(getattr(p, name)) == pytest.approx(
                float(getattr(pb, name)), rel=1.3e-15
            )
        # gamma L is the invariant carried by the waveguide.
        gl = float(ring.waveguide.gamma) * float(ring.length)
        assert gl == pytest.approx(
            float(base.waveguide.gamma) * float(base.length), rel=1.3e-15
        )


def test_l20_threshold_power_two_forms():
    ring = taylor_ring()
    grid = ring.grid(16)
    p = ring.coupled_mode_parameters(grid)
    a_tot = (ring.waveguide.alpha * ring.length + ring.coupling) / 2
    round_trip = a_tot**3 / (ring.waveguide.gamma * ring.length * ring.coupling)
    assert float(p.threshold_power) == pytest.approx(float(round_trip), rel=4 * EPS)
    # and the coupled-mode form written out
    eta = KAPPA_EX / (KAPPA_0 + KAPPA_EX)
    pth = (KAPPA_0 + KAPPA_EX) ** 2 * hbar * W0 / (8 * eta * G0)
    assert float(p.threshold_power) == pytest.approx(pth, rel=4 * EPS)


def test_l20_table_round_trip():
    ring = taylor_ring()
    p = ring.coupled_mode_parameters(ring.grid(N))
    again = kx.Resonator.from_coupled_mode(p, length=ring.length)
    assert isinstance(again.waveguide.dispersion, kx.Tabulated)
    assert again.group_index is None
    q = again.coupled_mode_parameters(again.grid(N))
    # The table's t_R is the spline slope at omega_0. The linear part of beta is
    # laid on the rounded nodes, which a cubic spline reproduces, so t_R and every
    # per-second rate come back to rounding: measured 1 eps (2 for g_0 ~ 1/t_R^2),
    # tolerance 4 eps.
    assert float(q.round_trip_time) == pytest.approx(
        float(p.round_trip_time), rel=4 * EPS
    )
    for name in ("d1", "g0", "linewidth", "intrinsic_linewidth", "external_linewidth"):
        assert float(getattr(q, name)) == pytest.approx(
            float(getattr(p, name)), rel=4 * EPS
        ), name
    # D_int is read at the nodes, where the spline is the data: the law is the
    # rounding of the table values, which reach mu_max D_1 t_R/L, against the
    # nonlinear part t_R D_int, i.e. eps mu_max D_1/max|D_int| = 7.2e-14 here.
    # Measured 1.5e-13 of max |D_int|, tolerance 3 x = 4.6e-13.
    assert rel(q.integrated_dispersion, p.integrated_dispersion) <= 4.6e-13
    # D_2 is the spline's second derivative of beta. On uniform knots, away from
    # the ends, a cubic spline's second derivative of a quartic is
    # f''(x) - h^2 f''''/12, i.e. D_2 - D_4/12 in mode units (h = 1). The rest is
    # the rounding of a second difference of the linear part, eps D_1 = 3.2e-4
    # rad/s: measured 9.2e-4 rad/s, tolerance 3 x = 2.8e-3 rad/s.
    assert abs(float(q.d2) - (float(p.d2) - DK[2] / 12)) <= 2.8e-3


def test_l20_integrated_dispersion_input_with_traced_values():
    ring = taylor_ring()
    p = ring.coupled_mode_parameters(ring.grid(N))

    @jax.jit
    def threshold(dint, g0):
        r = kx.Resonator.from_coupled_mode(
            carrier_frequency=F0,
            d1=D1,
            g0=g0,
            intrinsic_linewidth=KAPPA_0,
            external_linewidth=KAPPA_EX,
            length=LENGTH,
            integrated_dispersion=dint,
        )
        return r.coupling, r.waveguide.gamma

    theta, gamma = threshold(p.integrated_dispersion, G0)
    assert float(theta) == pytest.approx(KAPPA_EX * T_R, rel=4 * EPS)
    assert float(gamma) == pytest.approx(1.0, rel=1.6e-15)


def test_l20_complex_g0_gives_two_photon_loss():
    ring = taylor_ring(g0=G0 * (1 + 0.1j))
    assert complex(ring.waveguide.gamma) == pytest.approx(1.0 + 0.1j, rel=1.6e-15)
    p = ring.coupled_mode_parameters(ring.grid(16))
    # R: measured relative error 0; bound the floor of 3 eps
    assert complex(p.g0) == pytest.approx(G0 * (1 + 0.1j), rel=3 * EPS)
    # Only Re g0 sets the threshold.
    assert float(p.threshold_power) == pytest.approx(
        (KAPPA_0 + KAPPA_EX) ** 2 * hbar * W0 / (8 * 0.5 * G0), rel=4 * EPS
    )


def test_l20_raman_and_shock_pass_through():
    ring = taylor_ring(shock_time=2e-15, raman=kx.DampedOscillator())
    assert float(ring.waveguide.shock_time) == 2e-15
    assert isinstance(ring.waveguide.raman, kx.DampedOscillator)


# ---- error paths


def test_l21_exactly_one_dispersion_argument():
    with pytest.raises(ValueError, match="exactly one"):
        taylor_ring(integrated_dispersion=np.zeros(8))
    with pytest.raises(ValueError, match="exactly one"):
        taylor_ring(dispersion=None)


def test_l21_table_needs_concrete_d1():
    dint = jnp.zeros(8)

    def build(d1):
        return taylor_ring(dispersion=None, integrated_dispersion=dint, d1=d1).coupling

    with pytest.raises(TypeError, match="d1"):
        jax.jit(build)(D1)


def test_l20_integrated_dispersion_at_zero_is_zero():
    dint = np.zeros(8)
    dint[0] = 1.0
    with pytest.raises(ValueError, match=r"D_int\(0\)"):
        taylor_ring(dispersion=None, integrated_dispersion=dint)


def test_l20_integrated_dispersion_shape():
    with pytest.raises(ValueError, match="integrated_dispersion"):
        taylor_ring(dispersion=None, integrated_dispersion=np.zeros((4, 4)))
    with pytest.raises(ValueError, match="4"):
        taylor_ring(dispersion=None, integrated_dispersion=np.zeros(3))


@pytest.mark.parametrize("kex", [0.0, -1e6, 2 / T_R])
def test_l21_coupling_outside_unit_interval(kex):
    with pytest.raises(ValueError, match="coupling"):
        taylor_ring(external_linewidth=kex)


def test_l20_params_supply_every_number():
    ring = taylor_ring()
    p = ring.coupled_mode_parameters(ring.grid(16))
    with pytest.raises(ValueError, match="params"):
        kx.Resonator.from_coupled_mode(p, length=LENGTH, d1=D1)
    with pytest.raises(TypeError, match="length"):
        kx.Resonator.from_coupled_mode(p)  # ty: ignore[missing-argument]
    with pytest.raises(TypeError, match="d1"):
        kx.Resonator.from_coupled_mode(carrier_frequency=F0, length=LENGTH)


def test_l21_table_ring_refuses_a_grid_beyond_its_nodes():
    ring = taylor_ring()
    p = ring.coupled_mode_parameters(ring.grid(16))
    table = kx.Resonator.from_coupled_mode(p, length=LENGTH)
    # 16 nodes cover mu in [-8, 7]; 64 modes reach mu = -32.
    wide = kx.Grid.from_frequency(64, float(table.grid(16).time_window), F0)
    with pytest.raises(ValueError, match="table"):
        table.coupled_mode_parameters(wide)
    with pytest.raises(ValueError, match="table"):
        table.grid(64)


# ---- gfem bent ring (route A)

DATA = Path(__file__).resolve().parents[1] / "data" / "gfem_ring_bent.npz"
ROW = 7  # the 1550 nm row
Q_I = 1e5


def bent_ring(dispersion):
    z = np.load(DATA)
    fc = float(z["frequency"][ROW])
    w0 = 2 * math.pi * fc
    ng = float(z["n_g"][ROW].real)
    radius = float(z["bend_radius"])
    length = 2 * math.pi * radius
    wg = kx.Waveguide.from_gfem_arrays(
        z["frequency"],
        z["gamma"],
        z["gamma_nl"],
        carrier_frequency=fc,
        dispersion=dispersion,
        beta_2=z["beta_2"],
        beta_3=z["beta_3"],
    )
    # Critical coupling at Q_i: kappa_0 = omega_0 / Q_i, alpha L = theta.
    alpha = w0 * ng / (c * Q_I)
    wg = wg.replace(alpha=alpha)
    kwargs = dict(group_index=ng) if dispersion == "taylor" else {}
    return kx.Resonator(
        waveguide=wg, length=length, coupling=alpha * length, **kwargs
    ), z


def recipe(z):
    """gfem's ring recipe arithmetic on the carrier row (the table to reproduce)."""
    fc = float(z["frequency"][ROW])
    w0 = 2 * math.pi * fc
    ng = float(z["n_g"][ROW].real)
    b2 = float(z["beta_2"][ROW].real)
    gnl = float(z["gamma_nl"][ROW].real)
    radius = float(z["bend_radius"])
    length = 2 * math.pi * radius
    d1 = c / (ng * radius)
    d2 = -(c / ng) * d1**2 * b2
    g0 = hbar * w0 * c**2 * gnl / (ng**2 * length)
    kappa0 = w0 / Q_I
    pth = (2 * kappa0) ** 2 * hbar * w0 / (8 * 0.5 * g0)
    return d1, d2, g0, pth


def test_l20_fixture_loads_without_gfem():
    import sys

    z = np.load(DATA)
    assert z["frequency"].shape == (15,)
    assert float(z["bend_radius"]) == 10e-6
    assert "gfem" not in sys.modules


def test_l20_bent_ring_reproduces_the_printed_table():
    ring, _ = bent_ring("taylor")
    p = ring.coupled_mode_parameters(ring.grid(8))
    # The recipe page prints 1136.9 GHz, 341.1 MHz, 293.2 Hz and 10.273 mW: the
    # tolerance is half a unit of the last printed digit.
    assert abs(float(p.d1) / (2 * math.pi) / 1e9 - 1136.9) <= 0.05
    assert abs(float(p.d2) / (2 * math.pi) / 1e6 - 341.1) <= 0.05
    assert abs(float(p.g0.real) / (2 * math.pi) - 293.2) <= 0.05
    assert abs(float(p.threshold_power) * 1e3 - 10.273) <= 0.0005


def test_l20_bent_ring_taylor_route_equals_the_recipe_arithmetic():
    ring, z = bent_ring("taylor")
    d1, d2, g0, pth = recipe(z)
    p = ring.coupled_mode_parameters(ring.grid(8))
    # Same operations up to association: a few eps (measured 0 for D_1 and D_2, 2e-16
    # for g_0), tolerance 4 eps.
    assert float(p.d1) == pytest.approx(d1, rel=4 * EPS)
    assert float(p.d2) == pytest.approx(d2, rel=4 * EPS)
    assert float(p.g0.real) == pytest.approx(g0, rel=4 * EPS)
    assert float(p.threshold_power) == pytest.approx(pth, rel=4 * EPS)


def test_l20_bent_ring_table_route():
    ring, z = bent_ring("table")
    d1, d2, g0, pth = recipe(z)
    p = ring.coupled_mode_parameters(ring.grid(8))
    # t_R comes from the spline slope of beta, which differs from gfem's n_g/c by the
    # spline error: measured 7.8e-10 in D_1, tolerance x3. D_2 is the spline's second
    # derivative against gfem's beta_2: measured 5.7e-4, tolerance x3.
    assert float(p.d1) == pytest.approx(d1, rel=2.4e-9)
    assert float(p.d2) == pytest.approx(d2, rel=1.7e-3)
    assert float(p.g0.real) == pytest.approx(g0, rel=3 * 1.6e-9)
    # Critical coupling cancels t_R in the threshold: measured 0.
    assert float(p.threshold_power) == pytest.approx(pth, rel=4 * EPS)


def test_l20_bent_ring_table_to_numbers_to_table():
    ring, _ = bent_ring("table")
    grid = ring.grid(8)
    p = ring.coupled_mode_parameters(grid)
    again = kx.Resonator.from_coupled_mode(p, length=ring.length)

    # Per-round-trip phases L D(Omega) at the same Omega: the table rebuilt on the
    # nodes keeps them, up to the re-noded spline.
    # The frame term i (t_R - T_w) Omega is part of it: it absorbs the spline
    # slope that defines each t_R.
    def phase(res):
        t_r = res.length * res.waveguide.dispersion.derivative(grid.omega0)
        om = jnp.asarray(grid.offset_omega)
        return (
            res.length * res.waveguide.linear_operator(grid).imag
            + (t_r - grid.time_window) * om
        )

    # Law: the rounding of the rebuilt table's L beta, up to 2 pi mu_max = 25 rad,
    # against the 0.015 rad phase, i.e. 3.7e-13. Measured 2.6e-13, tolerance
    # 3 x = 7.8e-13. Only 8 modes: gfem's rows reach mu = -7.35, so the resonator
    # refuses 16.
    assert rel(phase(again), phase(ring)) <= 7.8e-13
    q = again.coupled_mode_parameters(again.grid(8))
    # t_R is the slope at omega_0 of a spline on 8 nodes, against that of gfem's 15
    # rows: they agree at the nodes, not in slope, and the not-a-knot ends sit 4
    # nodes from omega_0. Measured 7.0e-9, tolerance 3 x measured.
    assert float(q.round_trip_time) == pytest.approx(
        float(p.round_trip_time), rel=2.1e-8
    )
