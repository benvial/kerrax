import math
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kerrax as kx

EPS = np.finfo(np.float64).eps
C = 299792458.0

# Dudley et al. (2006) coefficients about 835 nm, $\beta_2,\dots,\beta_{10}$ in s$^k$/m.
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
GRID = kx.Grid(2**13, 12.5e-12, 835e-9)


def exact_taylor_phase(beta, om):
    """Exact rational value of sum_k beta_k Omega^k / k! and of sum |.| (as float)."""
    tot, absum = Fraction(0), Fraction(0)
    for j, b in enumerate(beta):
        k = j + 2
        term = Fraction(float(b)) * Fraction(float(om)) ** k / math.factorial(k)
        tot += term
        absum += abs(term)
    return tot, absum


def test_taylor_operator_matches_exact_rational_evaluation():
    wg = kx.Waveguide(dispersion=DUDLEY, gamma=0.1, alpha=0.7)
    d = np.asarray(wg.linear_operator(GRID))
    om = GRID.offset_omega
    idx = np.linspace(0, GRID.n_points - 1, 64).astype(int)
    for i in idx:
        tot, absum = exact_taylor_phase(DUDLEY, om[i])
        # B: Horner bound $|\delta D|\le(2n+2)\varepsilon\sum_k|\beta_k\Omega^k/k!|$
        # with
        # $n=10$ the highest power (the measured constant is $1.9\varepsilon\sum$).
        bound = (2 * 10 + 2) * EPS * float(absum)
        assert abs(d[i].imag - float(tot)) <= bound
        # exact: -alpha/2 is one subtraction of the float input, no rounding
        assert d[i].real == -0.35


def test_loss_part_of_the_propagator():
    wg = kx.Waveguide(dispersion=DUDLEY, gamma=0.1, alpha=0.7)
    d = wg.linear_operator(GRID)
    z = 1.0
    power = np.abs(np.asarray(jnp.exp(d * z))) ** 2
    # R: the modulus of $e^{i\varphi}$ is $\cos^2+\sin^2$ to $\sim\varepsilon$ whatever
    # $\varphi$ is,
    # and $e^{-\alpha z}$ to $\sim\varepsilon$: $10^{-14}$ relative, as for $2n+2=22$
    # operations.
    assert np.max(np.abs(power / math.exp(-0.7 * z) - 1)) < 1e-14


def test_empty_taylor_is_pure_loss_and_no_dispersion():
    wg = kx.Waveguide(dispersion=np.zeros(0), gamma=1.0, alpha=kx.alpha_from_db(3.0))
    d = np.asarray(wg.linear_operator(GRID))
    # exact: no phase terms; the real part is -alpha/2 with $\alpha=0.3\ln10$ for 3 dB/m
    assert np.all(d.imag == 0)
    # R: alpha_from_db is one product and the expected value another sequence
    # of three: each rounds once, so 4 eps relative.
    assert np.all(np.abs(d.real / (-0.5 * math.log(10) * 0.3) - 1) <= 4 * EPS)


def test_alpha_from_db():
    # 10 dB/m is a factor ten in power per metre: $e^{-\alpha}=0.1$
    assert float(jnp.exp(-kx.alpha_from_db(10.0))) == pytest.approx(0.1, rel=4 * EPS)


def make_beta_table(w0, span=0.5, n=41):
    w = w0 * (1 + span * np.linspace(-1, 1, n))
    u = w / w0 - 1
    beta = 7e6 * (1 + u + 0.5 * u**2 - 2 * u**3 + 3 * u**4)
    return w, beta


def test_table_operator_removes_frame_and_matches_taylor_of_a_polynomial():
    w0 = GRID.omega0
    w, _beta = make_beta_table(w0)
    # beta(omega) is a quartic in u: the spline reproduces a cubic exactly, so
    # use a cubic for an exact comparison with Taylor coefficients.
    u = w / w0 - 1
    cubic = 7e6 * (1 + u + 0.5 * u**2 - 2 * u**3)
    b2 = 7e6 * 1.0 / w0**2
    b3 = 7e6 * (-12.0) / w0**3
    wg_t = kx.Waveguide(dispersion=kx.Tabulated(w, cubic), gamma=0.1)
    wg_p = kx.Waveguide(dispersion=jnp.array([b2, b3]), gamma=0.1)
    om = GRID.offset_omega
    inside = np.abs(om) < 0.4 * w0
    a = np.asarray(wg_t.linear_operator(GRID)).imag[inside]
    b = np.asarray(wg_p.linear_operator(GRID)).imag[inside]
    # R: cubic spline error $\sim10\varepsilon\max|\beta|$ plus the frame subtraction;
    # the
    # phase scale is max|beta| ~ 1e7 /m, margin x100.
    assert np.max(np.abs(a - b)) < 1e3 * EPS * np.max(np.abs(cubic))


def test_table_operator_continues_linearly_and_holds_alpha():
    w0 = GRID.omega0
    w, beta = make_beta_table(w0, span=0.2)
    al = 3.0 + 0.5 * np.sin(np.linspace(0, 3, len(w)))
    wg = kx.Waveguide(
        dispersion=kx.Tabulated(w, beta), gamma=0.1, alpha=kx.Tabulated(w, al)
    )
    d = np.asarray(wg.linear_operator(GRID))
    om = GRID.omega
    beyond = om > w[-1]
    assert beyond.any()
    # exact: alpha is held at the edge sample outside the band
    assert np.all(d.real[beyond] == -0.5 * al[-1])
    # beta - beta0 - beta1 Omega is linear beyond the band: no second difference
    tab = wg.dispersion
    sorted_idx = np.argsort(GRID.offset_omega)
    ph = d.imag[sorted_idx][beyond[sorted_idx]]
    dd = np.diff(ph, 2)
    # R: second difference of ~1e7 rad/m values: $4\varepsilon\cdot10^7\cdot$ margin 100
    assert np.max(np.abs(dd)) < 400 * EPS * np.max(np.abs(ph)) + 1e-30
    assert tab.band == (w[0], w[-1])


def test_taylor_gradient_and_pytree_roundtrip():
    wg = kx.Waveguide(
        dispersion=jnp.array([-2e-26, 1e-40]),
        gamma=0.1 + 0.01j,
        alpha=0.5,
        shock_time=1e-15,
        carrier_frequency=GRID.carrier_frequency,
    )
    leaves, tree = jax.tree_util.tree_flatten(wg)
    back = jax.tree_util.tree_unflatten(tree, leaves)
    assert back.carrier_frequency == wg.carrier_frequency
    assert len(leaves) == 4  # dispersion, gamma, alpha, shock_time; raman None is empty

    def f(w):
        return jnp.sum(jnp.abs(w.linear_operator(GRID)))

    g = jax.jit(jax.grad(f))(wg)
    assert np.isfinite(np.asarray(g.alpha))


def test_table_gradient_through_waveguide():
    w0 = GRID.omega0
    w, beta = make_beta_table(w0)

    def f(y):
        wg = kx.Waveguide(dispersion=kx.Tabulated(w, y), gamma=0.1)
        return jnp.sum(jnp.sin(1e-9 * wg.linear_operator(GRID).imag))

    g = np.asarray(jax.grad(f)(jnp.asarray(beta)))
    k = 25
    h = 1e3  # rad/m; central-difference truncation $h^2(10^{-9})^3\sim10^{-21}$
    e = np.zeros_like(beta)
    e[k] = h
    fd = (f(jnp.asarray(beta + e)) - f(jnp.asarray(beta - e))) / (2 * h)
    # R: the sum of 8192 terms, each $\sim\varepsilon$: $8192\,\varepsilon/h$, relative
    # $10^{-6}$ of $|\mathrm{fd}|$
    assert abs(g[k] - float(fd)) < 1e-6 * max(abs(float(fd)), 1e-12)


def test_carrier_check():
    f0 = GRID.carrier_frequency
    bad = kx.Waveguide(dispersion=DUDLEY, gamma=0.1, carrier_frequency=f0 * (1 + 2e-9))
    with pytest.raises(ValueError, match=r"Grid\.from_frequency"):
        bad.linear_operator(GRID)
    ok = kx.Waveguide(dispersion=DUDLEY, gamma=0.1, carrier_frequency=f0 * (1 + 5e-10))
    ok.linear_operator(GRID)
    g2 = kx.Grid.from_frequency(2**10, 1e-12, ok.carrier_frequency)
    ok.linear_operator(g2)


def test_carrier_outside_a_table_is_an_error():
    w0 = GRID.omega0
    w = w0 * np.linspace(1.1, 1.3, 8)
    tab = kx.Tabulated(w, np.linspace(1e7, 2e7, 8))
    with pytest.raises(ValueError, match="outside the dispersion table"):
        kx.Waveguide(dispersion=tab, gamma=0.1).linear_operator(GRID)
    wg = kx.Waveguide(dispersion=np.zeros(0), gamma=kx.Tabulated(w, np.ones(8)))
    with pytest.raises(ValueError, match="outside the gamma table"):
        wg._gamma_at_carrier(GRID)
    # a loss table narrower than the grid, not containing omega_0, is fine
    kx.Waveguide(dispersion=np.zeros(0), gamma=0.1, alpha=tab).linear_operator(GRID)


def test_tabulated_gamma_is_read_at_the_carrier():
    w0 = GRID.omega0
    w = w0 * np.linspace(0.8, 1.2, 9)
    gam = (1 + 0.5 * np.linspace(-1, 1, 9)) * (1 + 0.1j)
    wg = kx.Waveguide(dispersion=np.zeros(0), gamma=kx.Tabulated(w, gam))
    assert complex(wg._gamma_at_carrier(GRID)) == pytest.approx(1 + 0.1j, rel=1e-13)


def test_validation_errors():
    with pytest.raises(ValueError, match="Im gamma"):
        kx.Waveguide(dispersion=DUDLEY, gamma=1.0 - 0.1j)
    with pytest.raises(TypeError, match="alpha"):
        kx.Waveguide(dispersion=DUDLEY + 1e-30j, gamma=1.0)
    with pytest.raises(TypeError, match="power attenuation"):
        kx.Waveguide(dispersion=DUDLEY, gamma=1.0, alpha=1.0 + 1.0j)
    w = np.linspace(1e15, 2e15, 5)
    with pytest.raises(TypeError, match="real"):
        kx.Waveguide(dispersion=kx.Tabulated(w, np.ones(5) + 1j), gamma=1.0)
    with pytest.raises(TypeError, match="real"):
        kx.Waveguide(
            dispersion=DUDLEY, gamma=1.0, alpha=kx.Tabulated(w, np.ones(5) + 1j)
        )
    assert kx.Waveguide(dispersion=DUDLEY, gamma=1.0, raman=None).raman is None
    resp = kx.DampedOscillator()
    assert kx.Waveguide(dispersion=DUDLEY, gamma=1.0, raman=resp).raman is resp
    with pytest.raises(TypeError, match="RamanResponse"):
        kx.Waveguide(dispersion=DUDLEY, gamma=1.0, raman="debye")


def test_gain_is_allowed():
    wg = kx.Waveguide(dispersion=np.zeros(0), gamma=1.0, alpha=-0.2)
    assert np.all(np.asarray(wg.linear_operator(GRID)).real == 0.1)
