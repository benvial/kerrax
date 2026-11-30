"""The gfem adapter: conventions, row handling, errors, gradients, no gfem import."""

import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kerrax as kx
from kerrax._gfem import gfem_parameters, gfem_parameters_from_arrays

EPS = np.finfo(np.float64).eps
C = 299792458.0
F0 = C / 1.55e-6

PUBLIC_NAMES = [
    "CoupledModeParameters",
    "DampedOscillator",
    "DetuningScan",
    "EvolutionResult",
    "Grid",
    "HollenbeckCantrell",
    "LinAgrawal",
    "PropagationError",
    "PropagationResult",
    "Pump",
    "RamanResponse",
    "RamanWindowWarning",
    "Resonator",
    "SampledRaman",
    "SolverOptions",
    "SteadyState",
    "SteadyStateError",
    "SteadyStateOptions",
    "StepSchedule",
    "Tabulated",
    "Waveguide",
    "__version__",
    "alpha_from_db",
    "conventions",
    "dispersion_length",
    "evolve",
    "gaussian_pulse",
    "homogeneous_state",
    "nonlinear_length",
    "propagate",
    "sech_pulse",
    "soliton_ansatz",
    "soliton_order",
    "soliton_peak_power",
    "soliton_period",
    "steady_state",
    "vacuum_noise",
]


def test_public_names_are_the_documented_set():
    assert kx.__all__ == PUBLIC_NAMES
    for name in PUBLIC_NAMES:
        assert hasattr(kx, name)


def synthetic(n=9, span=0.1):
    """A known guide in gfem's conventions, rows ascending about F0 (row n//2)."""
    f = F0 * (1.0 + np.linspace(-span, span, n))
    f[n // 2] = F0
    om = 2 * np.pi * f
    x = (om - 2 * np.pi * F0) * 1e-14  # scaled offset keeps the polynomials $O(1)$
    beta = 1e7 + 5e6 * x + 3e3 * x**2 - 2e2 * x**3 + 4.0 * x**4
    alpha_f = 0.5 + 0.2 * x
    d = 1e-14
    # $\beta''$ and $\beta'''$ of the quartic; imaginary part $-\alpha_f''=0$ (linear
    # $\alpha_f$)
    b2 = (6e3 - 12e2 * x + 48.0 * x**2) * d**2 + 0j
    b3 = (-12e2 + 96.0 * x) * d**3 + 0j
    return SimpleNamespace(
        f=f,
        beta=beta,
        alpha_f=alpha_f,
        gamma=alpha_f + 1j * beta,
        beta_2=b2,
        beta_3=b3,
        gamma_nl=(176.7 + 43.6j) * (1 + 0.01 * x),
    )


def test_conversions_are_single_exact_operations():
    s = synthetic()
    out = gfem_parameters_from_arrays(
        s.f, s.gamma, s.gamma_nl, carrier_frequency=F0, beta_2=s.beta_2, beta_3=s.beta_3
    )
    i = s.f.size // 2
    # Each output is one operation on the stored numbers (imag, 2*real, real, copy):
    # bitwise equal.
    np.testing.assert_array_equal(out["phase_constant"], s.beta)
    np.testing.assert_array_equal(out["alpha"], 2 * s.alpha_f)
    np.testing.assert_array_equal(out["angular_frequency"], 2 * np.pi * s.f)
    assert out["carrier_alpha"] == 2 * s.alpha_f[i]
    np.testing.assert_array_equal(
        out["dispersion_coefficients"], [s.beta_2[i].real, s.beta_3[i].real]
    )
    assert out["nonlinear_coefficient"] == s.gamma_nl[i]
    assert out["carrier_frequency"] == F0


def test_sign_pairing_gives_normal_dispersion_positive():
    # gfem stores $\beta_2-i\alpha_2$ for $e^{+i\omega t}$: the real part is $\beta_2$.
    f = F0 * np.array([0.99, 1.0, 1.01])
    out = gfem_parameters_from_arrays(
        f, 1e7j * np.ones(3), carrier_frequency=F0, beta_2=(2e-26 - 3e-28j) * np.ones(3)
    )
    assert float(out["dispersion_coefficients"][0]) == 2e-26
    assert out["dispersion_coefficients"].shape == (1,)


def test_row_order_is_irrelevant():
    s = synthetic()
    args = (s.f, s.gamma, s.gamma_nl)
    ref = gfem_parameters_from_arrays(
        *args, carrier_frequency=F0, beta_2=s.beta_2, beta_3=s.beta_3
    )
    rng = np.random.default_rng(0)
    for perm in (np.arange(s.f.size)[::-1], rng.permutation(s.f.size)):
        out = gfem_parameters_from_arrays(
            *(np.asarray(a)[perm] for a in args),
            carrier_frequency=F0,
            beta_2=s.beta_2[perm],
            beta_3=s.beta_3[perm],
        )
        for key in ref:
            np.testing.assert_array_equal(np.asarray(out[key]), np.asarray(ref[key]))


def test_carrier_must_be_a_row():
    s = synthetic()
    kw = {"beta_2": s.beta_2}
    gfem_parameters_from_arrays(s.f, s.gamma, carrier_frequency=F0 * (1 + 5e-10), **kw)
    with pytest.raises(ValueError, match="not a row") as err:
        gfem_parameters_from_arrays(
            s.f, s.gamma, carrier_frequency=F0 * (1 + 2e-9), **kw
        )
    assert "PortMode" in str(err.value)
    with pytest.raises(ValueError, match="not a row"):
        gfem_parameters_from_arrays(s.f, s.gamma, carrier_frequency=F0 * 1.003, **kw)


def test_array_validation():
    s = synthetic()
    with pytest.raises(ValueError, match="1-D"):
        gfem_parameters_from_arrays(s.f[None], s.gamma[None], carrier_frequency=F0)
    with pytest.raises(ValueError, match="shape"):
        gfem_parameters_from_arrays(s.f, s.gamma[:-1], carrier_frequency=F0)
    with pytest.raises(ValueError, match="positive"):
        gfem_parameters_from_arrays(-s.f, s.gamma, carrier_frequency=F0)
    with pytest.raises(ValueError, match="repeated"):
        gfem_parameters_from_arrays(
            np.r_[s.f, s.f[0]], np.r_[s.gamma, s.gamma[0]], carrier_frequency=F0
        )
    with pytest.raises(TypeError, match="traced"):
        jax.jit(
            lambda f: gfem_parameters_from_arrays(f, s.gamma, carrier_frequency=F0)[
                "alpha"
            ]
        )(s.f)


def fake_results(s, **over):
    mode = SimpleNamespace(
        frequency=s.f, gamma=s.gamma, beta_2=s.beta_2, beta_3=s.beta_3, port=1, mode=0
    )
    kerr = SimpleNamespace(frequency=s.f, gamma_nl=s.gamma_nl, port=1, mode=0)
    for k, v in over.items():
        setattr(kerr if k.startswith("kerr_") else mode, k.removeprefix("kerr_"), v)
    return mode, kerr


def test_reader_on_duck_typed_objects():
    s = synthetic()
    mode, kerr = fake_results(s)
    out = gfem_parameters(mode, kerr, carrier_frequency=F0)
    assert out["nonlinear_coefficient"] == s.gamma_nl[s.f.size // 2]
    assert gfem_parameters(mode, carrier_frequency=F0)["nonlinear_coefficient"] is None
    mode.beta_2 = None
    assert (
        gfem_parameters(mode, kerr, carrier_frequency=F0)["dispersion_coefficients"]
        is None
    )


def test_reader_errors():
    s = synthetic()
    for over, match in (
        ({"kerr_port": 2}, "kerr.port"),
        ({"kerr_mode": 3}, "kerr.mode"),
        ({"kerr_frequency": s.f * (1 + 1e-6)}, "frequency"),
    ):
        mode, kerr = fake_results(s, **over)
        with pytest.raises(ValueError, match=match):
            gfem_parameters(mode, kerr, carrier_frequency=F0)
    mode, kerr = fake_results(s)
    del mode.gamma
    with pytest.raises(TypeError, match="'gamma'"):
        gfem_parameters(mode, kerr, carrier_frequency=F0)
    mode, kerr = fake_results(s)
    del kerr.gamma_nl
    with pytest.raises(TypeError, match="kerr_nonlinearity"):
        gfem_parameters(mode, kerr, carrier_frequency=F0)


def test_adapter_runs_without_gfem_installed():
    script = textwrap.dedent(
        """
        import sys
        sys.modules["gfem"] = None  # any `import gfem` now fails
        from types import SimpleNamespace
        import numpy as np
        import kerrax as kx
        f = 1.9e14 * (1 + np.linspace(-0.1, 0.1, 5))
        mode = SimpleNamespace(
            frequency=f, gamma=1e7j + 0.1 + 0 * f, beta_2=-1e-24 + 0 * f,
            beta_3=None, port=0, mode=0)
        kerr = SimpleNamespace(frequency=f, gamma_nl=(100 + 1j) + 0 * f, port=0, mode=0)
        wg = kx.Waveguide.from_gfem(
            mode, kerr, carrier_frequency=f[2], dispersion="taylor")
        assert wg.carrier_frequency == f[2]
        assert float(wg.dispersion[0]) == -1e-24
        print("ok")
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_gradient_chain_through_the_adapter():
    s = synthetic()
    kw = {"carrier_frequency": F0, "beta_2": s.beta_2}
    i = s.f.size // 2
    a, b = s.alpha_f, s.beta

    def scalar(p):
        out = gfem_parameters_from_arrays(
            s.f, p * a + 1j * p**2 * b, p * s.gamma_nl, **kw
        )
        return (
            jnp.sum(out["alpha"] ** 2)
            + jnp.sum(out["phase_constant"])
            + jnp.real(out["nonlinear_coefficient"])
            + out["carrier_alpha"]
        )

    p = 1.3
    # $\partial/\partial p$: $8p\sum a^2+2p\sum
    # b+\mathrm{Re}\,\gamma_{\mathrm{nl},i}+2a_i$. Same arithmetic up to
    # reordering of an $n$-term sum: a few $n\varepsilon$ relative.
    exact = 8 * p * np.sum(a**2) + 2 * p * np.sum(b) + s.gamma_nl[i].real + 2 * a[i]
    tol = 8 * s.f.size * EPS * abs(exact)
    assert abs(float(jax.grad(scalar)(p)) - exact) < tol
    assert abs(float(jax.jit(jax.grad(scalar))(p)) - exact) < tol


def strip_path():
    return Path(__file__).resolve().parents[1] / "data" / "gfem_strip.npz"


@pytest.fixture(scope="module")
def fixture_rows():
    return dict(np.load(strip_path()))


def test_recorded_strip_through_both_routes(fixture_rows):
    d = fixture_rows
    f = d["frequency"]
    i = int(np.argmin(np.abs(f - F0)))
    f0 = float(f[i])
    common = {"carrier_frequency": f0, "gamma_nl": d["gamma_nl"]}
    table = kx.Waveguide.from_gfem_arrays(f, d["gamma"], dispersion="table", **common)
    taylor = kx.Waveguide.from_gfem_arrays(
        f,
        d["gamma"],
        dispersion="taylor",
        beta_2=d["beta_2"],
        beta_3=d["beta_3"],
        **common,
    )
    # Taylor route: one operation on the stored numbers, exact.
    np.testing.assert_array_equal(
        taylor.dispersion, [d["beta_2"][i].real, d["beta_3"][i].real]
    )
    assert float(taylor.alpha) == 2 * d["gamma"][i].real
    assert complex(taylor.gamma) == d["gamma_nl"][i]
    assert float(taylor.dispersion[0]) < 0  # anomalous at 1550 nm
    # Table route against gfem's exact derivatives at interior rows. Bounds are the
    # spline's measured fit errors ($\beta_1$ $5.7\times10^{-8}$, $\beta_2$
    # $6.0\times10^{-4}$ relative at interior
    # rows) with margin: 1e-6 and 3e-3.
    tab = table.dispersion
    assert isinstance(tab, kx.Tabulated)
    order = np.argsort(f)
    w = 2 * np.pi * f[order]
    ng = d["n_g"][order].real
    b2 = d["beta_2"][order].real
    inner = slice(2, -2)
    slope = np.asarray(tab.derivative(w[inner]))
    curv = np.asarray(tab.derivative(w[inner], 2))
    np.testing.assert_allclose(slope, ng[inner] / C, rtol=1e-6, atol=0)
    np.testing.assert_allclose(curv, b2[inner], rtol=3e-3, atol=0)
    assert np.all(curv < 0)
    assert tab.band == (w[0], w[-1])


def guarded(fn):
    """Stand-in for gfem's beta_k: the backward pass refuses a real cotangent."""

    @jax.custom_vjp
    def f(x):
        return fn(x)

    def fwd(x):
        return fn(x), None

    def bwd(_, _ct):
        raise RuntimeError("instantiated cotangent reached the beta_k stand-in")

    f.defvjp(fwd, bwd)
    return f


def test_unused_route_never_reaches_the_guarded_leaves():
    n = 9
    f = F0 * (1.0 + np.linspace(-0.05, 0.05, n))
    f[n // 2] = F0
    off = 2 * np.pi * (f - F0)
    grid = kx.Grid(64, 20e-12, 1.55e-6)
    pulse = kx.sech_pulse(grid, peak_power=0.02, t0=1e-12)
    steps = 8
    sched = kx.StepSchedule(
        fractions=jnp.full((1, steps), 1.0 / steps),
        accepted=jnp.asarray([steps]),
        rejected=jnp.asarray([0]),
    )
    beta_2 = guarded(lambda p: p * jnp.full(n, -2e-24))

    def objective(p, route):
        # beta in the retarded frame ($\beta_0=\beta_1=0$): the table's values stay
        # $O(100)$ rad/m, so rounding in the frame subtraction stays far below the
        # finite-difference noise bound derived below.
        gamma = 0.1 + 1j * (p * -2e-24 * off**2 / 2)
        wg = kx.Waveguide.from_gfem_arrays(
            f,
            gamma,
            (100.0 + 1.0j) * jnp.ones(n),
            carrier_frequency=F0,
            dispersion=route,
            beta_2=beta_2(p),
        )
        res = kx.propagate(
            pulse,
            wg,
            grid,
            z=0.3,
            options=kx.SolverOptions(max_steps=steps),
            schedule=sched,
        )
        t = jnp.asarray(grid.time)
        power = res.power[-1]
        return (
            jnp.sum(t**2 * power) / jnp.sum(power) / (1e-12) ** 2
        )  # rms width squared

    P0 = 1.5  # dispersion 1.5x the soliton value: the pulse breathes, J depends on p
    table = jax.jit(lambda p: objective(p, "table"))
    g = float(jax.jit(jax.grad(lambda p: objective(p, "table")))(P0))
    # Central difference, step $h=10^{-6}$: truncation $h^2J'''/6\sim10^{-13}$ relative,
    # round-off $\varepsilon\max|\beta|z/h$ with $\max|\beta|\sim2\times10^2$ rad/m,
    # $z=0.3$ m: $\sim10^{-8}$
    # relative to $J'=O(1)$. Tolerance 1e-6 relative (two decades margin).
    h = 1e-6
    fd = (float(table(P0 + h)) - float(table(P0 - h))) / (2 * h)
    assert abs(g - fd) < 1e-6 * abs(fd)
    assert abs(fd) > 1e-2  # the objective does depend on p
    # positive control: the Taylor route reads beta_2, whose backward pass raises
    with pytest.raises(RuntimeError, match="instantiated cotangent"):
        jax.grad(lambda p: objective(p, "taylor"))(P0)


def test_from_gfem_arrays_argument_errors():
    s = synthetic()
    base = {"carrier_frequency": F0}
    with pytest.raises(ValueError, match="kerr_nonlinearity"):
        kx.Waveguide.from_gfem_arrays(s.f, s.gamma, dispersion="table", **base)
    with pytest.raises(ValueError, match="pass one"):
        kx.Waveguide.from_gfem_arrays(
            s.f, s.gamma, s.gamma_nl, gamma=1.0, dispersion="table", **base
        )
    with pytest.raises(ValueError, match="table"):
        kx.Waveguide.from_gfem_arrays(
            s.f, s.gamma, s.gamma_nl, dispersion="taylor", **base
        )
    with pytest.raises(ValueError, match="'taylor' or 'table'"):
        kx.Waveguide.from_gfem_arrays(
            s.f,
            s.gamma,
            s.gamma_nl,
            dispersion="both",  # ty: ignore[invalid-argument-type]
            **base,
        )
    wg = kx.Waveguide.from_gfem_arrays(
        s.f, s.gamma, dispersion="table", gamma=2.0, **base
    )
    assert float(wg.gamma) == 2.0
    assert wg.carrier_frequency == F0
    assert isinstance(wg.alpha, kx.Tabulated)
