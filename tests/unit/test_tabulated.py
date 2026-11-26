import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kerrax as kx

EPS = np.finfo(np.float64).eps
C = 299792458.0


def dense_not_a_knot(x, y, xq):
    """Test-local dense not-a-knot solve: value, first and second derivative."""
    n = len(x)
    h = np.diff(x)
    a = np.zeros((n, n))
    b = np.zeros(n)
    for i in range(1, n - 1):
        a[i, i - 1 : i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        b[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    a[0, :3] = h[1], -(h[0] + h[1]), h[0]
    a[-1, -3:] = h[-1], -(h[-2] + h[-1]), h[-2]
    m = np.linalg.solve(a, b)
    k = np.clip(np.searchsorted(x, xq) - 1, 0, n - 2)
    hh = x[k + 1] - x[k]
    t0, t1 = xq - x[k], x[k + 1] - xq
    y0, y1, m0, m1 = y[k], y[k + 1], m[k], m[k + 1]
    a0, a1 = y0 / hh - m0 * hh / 6, y1 / hh - m1 * hh / 6
    val = (m0 * t1**3 + m1 * t0**3) / (6 * hh) + a0 * t1 + a1 * t0
    d1 = (-m0 * t1**2 + m1 * t0**2) / (2 * hh) - a0 + a1
    d2 = (m0 * t1 + m1 * t0) / hh
    return val, d1, d2


def make_table():
    """31 non-uniform knots about 1550 nm (+-20 %), beta = quartic + sine in 1/m."""
    rng = np.random.default_rng(3)
    # distinct, quasi-uniform in frequency: jitter the uniform frequency grid
    w0 = 2 * np.pi * C / 1550e-9
    w = w0 * (1 + 0.2 * (np.linspace(-1, 1, 31) + rng.uniform(-0.01, 0.01, 31)))
    u = (w - w0) / w0
    beta = 7e6 * (1 + u + 0.5 * u**2 - 2 * u**3 + 3 * u**4 + 0.05 * np.sin(9 * u))
    return w, beta, w0


def test_spline_matches_dense_not_a_knot_and_derivatives():
    w, beta, _ = make_table()
    tab = kx.Tabulated(w, beta)
    wq = np.linspace(w[0], w[-1], 1002)[1:-1]
    ref = dense_not_a_knot(w, beta, wq)
    got = (
        np.asarray(tab(wq)),
        np.asarray(tab.derivative(wq, 1)),
        np.asarray(tab.derivative(wq, 2)),
    )
    hmin = np.min(np.diff(w))
    for k in range(3):
        # R: the not-a-knot system is well conditioned (condition $\lesssim10$ on
        # quasi-uniform knots) so the error is $\sim10\varepsilon\max|\beta|/h^k$; the
        # bound 1e-13 leaves a factor ~45 of margin.
        bound = 1e-13 * np.max(np.abs(beta)) / hmin**k
        assert np.max(np.abs(got[k] - ref[k])) < bound


def test_cubic_is_reproduced_and_sorting_is_applied():
    w, _beta, w0 = make_table()
    u = (w - w0) / w0
    cubic = 3e6 * (1 + u - 2 * u**2 + 5 * u**3)
    perm = np.random.default_rng(0).permutation(len(w))
    tab = kx.Tabulated(w[perm], cubic[perm])
    wq = np.linspace(w[0], w[-1], 500)
    uq = (wq - w0) / w0
    exact = 3e6 * (1 + uq - 2 * uq**2 + 5 * uq**3)
    # R: same bound as above, $k=0$.
    assert np.max(np.abs(np.asarray(tab(wq)) - exact)) < 1e-13 * np.max(np.abs(cubic))


def test_from_wavelength_any_order():
    lam = np.array([1.6, 1.5, 1.4, 1.3, 1.55]) * 1e-6
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    tab = kx.Tabulated.from_wavelength(lam, vals)
    assert np.all(np.diff(tab.omega) > 0)
    assert tab.band == (tab.omega[0], tab.omega[-1])
    # exact: a knot is read back as its sample (edge values are the samples)
    assert float(tab(2 * np.pi * C / 1.3e-6)) == pytest.approx(4.0, rel=4 * EPS)


def test_outside_band_linear_and_constant():
    w, beta, _ = make_table()
    tab = kx.Tabulated(w, beta)
    lo, hi = tab.band
    far = np.array([lo - 3e13, lo - 1.0, hi + 1.0, hi + 5e13])
    d_lo = float(tab.derivative(lo))
    d_hi = float(tab.derivative(hi))
    expect = np.array(
        [
            beta[0] + d_lo * (far[0] - lo),
            beta[0] + d_lo * (far[1] - lo),
            beta[-1] + d_hi * (far[2] - hi),
            beta[-1] + d_hi * (far[3] - hi),
        ]
    )
    hmin = np.min(np.diff(w))
    # R: the edge slope is a derivative, error bound of the in-band check at $k=1$,
    # times the lever arm |omega - omega_b|.
    lever = np.abs(far - np.array([lo, lo, hi, hi]))
    got = np.asarray(tab(far))
    assert np.all(
        np.abs(got - expect)
        <= 4 * EPS * np.abs(expect) + 1e-13 * np.max(np.abs(beta)) / hmin * lever
    )
    # exact: the continuation is C1 at the edge
    assert float(tab.derivative(far[0])) == pytest.approx(d_lo, rel=4 * EPS)
    # constant: the edge sample, within $4\varepsilon$ relative (exactly equal here)
    const = np.asarray(tab(far, outside="constant"))
    assert np.all(
        np.abs(const - np.array([beta[0], beta[0], beta[-1], beta[-1]]))
        <= 4 * EPS * np.abs(beta[0]) + 4 * EPS * np.abs(beta[-1])
    )


def test_construction_errors():
    w = np.linspace(1e15, 2e15, 4)
    with pytest.raises(ValueError, match="at least 4"):
        kx.Tabulated(w[:3], np.ones(3))
    with pytest.raises(ValueError, match="repeated"):
        kx.Tabulated(np.array([1.0, 2.0, 2.0, 3.0]), np.ones(4))
    with pytest.raises(ValueError, match="finite"):
        kx.Tabulated(np.array([1.0, 2.0, np.nan, 3.0]), np.ones(4))
    with pytest.raises(ValueError, match="equal length"):
        kx.Tabulated(w, np.ones(5))


def test_four_row_table_and_complex_split():
    w = np.array([1.0, 2.0, 3.5, 4.0]) * 1e15
    y = np.array([1.0, 3.0, 2.0, 5.0])
    z = y + 1j * y[::-1]
    t = kx.Tabulated(w, z)
    xq = np.array([1.5e15, 3.8e15])
    re = np.asarray(kx.Tabulated(w, y)(xq))
    im = np.asarray(kx.Tabulated(w, y[::-1])(xq))
    # exact: complex values are the two real splines, same operations
    assert np.array_equal(np.asarray(t(xq)), re + 1j * im)


def test_gradient_through_the_table_matches_finite_difference():
    w, beta, w0 = make_table()
    wq = np.linspace(w[2], w[-3], 40)

    def f(y):
        t = kx.Tabulated(w, y)
        return jnp.sum(jnp.sin(1e-7 * t(wq))) + 1e-7 * t.derivative(w0)

    g = np.asarray(jax.grad(f)(jnp.asarray(beta)))
    k = 14
    # FD step: f depends on one sample through $\sin(10^{-7}t)$; the central
    # difference truncation is $h^2f'''/6\sim h^2(10^{-7})^3\sim10^{-15}$ ($h=10^3$
    # rad/m),
    # the round-off is $\varepsilon|f|/h\sim10^{-17}$; the check is 1e-8 relative.
    h = 1e3
    e = np.zeros_like(beta)
    e[k] = h
    fd = (f(jnp.asarray(beta + e)) - f(jnp.asarray(beta - e))) / (2 * h)
    assert abs(g[k] - float(fd)) < 1e-8 * max(abs(float(fd)), 1e-7)
