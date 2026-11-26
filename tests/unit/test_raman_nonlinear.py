import warnings

import jax
import numpy as np
import pytest

import kerrax as kx
from kerrax._nonlinear import nonlinear_operator
from kerrax._raman import check_raman_window

FS = 1e-15
GRID = kx.Grid(4096, 8e-12, 1550e-9)


def _hermitian_err(h):
    # Real h means $H(-\Omega_k)=\overline{H(\Omega_k)}$; index $N-k$ mirrors $k$. The
    # Nyquist bin $k=N/2$ has no $+\Omega$ partner on the grid, so it is excluded.
    n = h.size
    k = np.arange(1, n // 2)
    return np.max(np.abs(h[n - k] - np.conj(h[k])))


@pytest.mark.parametrize(
    "resp", [kx.DampedOscillator(), kx.LinAgrawal(), kx.HollenbeckCantrell()]
)
def test_transfer_unit_and_hermitian(resp):
    h = np.asarray(resp.transfer_function(GRID))
    assert abs(h[0] - 1) < 1e-14  # R: exact by construction / self-normalised
    # R: closed forms are even/odd in $\Omega$ to a few $\varepsilon$; the sampled
    # path's
    # FFT symmetry error is $\sim\varepsilon\log_2N\sum|h|$, bounded by $10^{-13}$.
    assert _hermitian_err(h) < 1e-13


def test_raman_and_decay_times():
    bw, la, hc = kx.DampedOscillator(), kx.LinAgrawal(), kx.HollenbeckCantrell()
    assert abs(bw.raman_time / FS - 1.462) < 5e-4  # quoted to 4 digits
    assert abs(la.raman_time / FS - 1.572) < 5e-4
    assert abs(hc.raman_time / FS - 2.464) < 0.01 * 2.464  # 1% (quadrature, inferred)
    assert bw.decay_time == 32 * FS
    assert (
        abs(float(la.decay_time) - 96 * FS) < 1e-27
    )  # max() returns tau_b exactly up to 1 ulp of the literal
    assert hc.decay_time > 0
    # raman_time is the slope of Im H at 0: compare with the closed form
    w = 1e9
    g = kx.Grid(2, 1.0, 1550e-9)  # only used for the formula below
    del g
    tau1, tau2 = 12.2 * FS, 32 * FS
    h = lambda x: (tau1**2 + tau2**2) / (tau1**2 * (1 - 1j * x * tau2) ** 2 + tau2**2)  # noqa: E731
    slope = (h(w).imag - h(-w).imag) / (2 * w)
    # Central difference: truncation $(\omega\tau)^2\sim10^{-12}$ relative,
    # round-off $\sim10^{-16}/(\omega\,\mathrm{slope}\,\tau)$.
    assert abs(0.18 * slope / bw.raman_time - 1) < 1e-9


def test_sampled_vs_closed_form():
    g = kx.Grid(10000, 10e-12, 1550e-9)  # dt = 1 fs
    bw = kx.DampedOscillator()
    t = np.arange(g.n_points) * g.dt
    tau1, tau2 = bw.tau1, bw.tau2
    h = (tau1**2 + tau2**2) / (tau1 * tau2**2) * np.exp(-t / tau2) * np.sin(t / tau1)
    s = kx.SampledRaman(samples=h, dt=g.dt, fraction=0.18)
    exact = np.asarray(bw.transfer_function(g))
    band = np.abs(g.offset_omega) < 2 * np.pi * 40e12
    err = np.max(np.abs(np.asarray(s.transfer_function(g)) - exact)[band])
    # 3x the measured value; trapezoid $O(\Delta t^2)$.
    assert err < 2e-3
    assert s.decay_time is None
    with pytest.raises(ValueError, match="dt"):
        kx.SampledRaman(samples=h, dt=2 * g.dt, fraction=0.1).transfer_function(g)
    with pytest.raises(ValueError, match="samples"):
        kx.SampledRaman(samples=h[:-1], dt=g.dt, fraction=0.1).transfer_function(g)


def test_fraction_is_a_leaf():
    bw = kx.DampedOscillator()
    leaves = jax.tree_util.tree_leaves(bw)
    assert 0.18 in leaves
    assert len(leaves) == 3
    assert bw.replace(fraction=0.3).fraction == 0.3


def test_nonlinear_operator_matches_direct_clipped_formula():
    # $\Delta t=2$ fs $<\lambda/(2c)=2.58$ fs, so the grid reaches $\Omega<-\omega_0$.
    g = kx.Grid(1024, 2.048e-12, 1550e-9)
    om = g.offset_omega
    assert om.min() < -g.omega0
    rng = np.random.default_rng(3)
    spec = (rng.normal(size=g.n_points) + 1j * rng.normal(size=g.n_points)) * np.exp(
        -((om / (2 * np.pi * 20e12)) ** 2)
    )
    gamma, fr, tau = 0.1 + 0.03j, 0.18, 1 / g.omega0
    resp = kx.DampedOscillator()
    H = np.asarray(resp.transfer_function(g))
    got = np.asarray(
        nonlinear_operator(
            spec,
            gamma=gamma,
            fraction=fr,
            raman_transfer=H,
            tau_shock=tau,
            offset_omega=om,
        )
    )
    a = np.fft.fft(spec)
    p = np.abs(a) ** 2
    conv = np.fft.fft(H * np.fft.ifft(p))
    ge = (1 - fr) * gamma.real + 1j * gamma.imag
    ref = (
        1j
        * np.maximum(1 + tau * om, 0)
        * np.fft.ifft(a * (ge * p + fr * gamma.real * conv))
    )
    err = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
    # R: about 3 FFTs at $\varepsilon\log_2N$ each, times 10.
    assert err < 1e-13
    clipped = 1 + tau * om <= 0
    assert clipped.any()
    assert np.all(got[clipped] == 0)


def test_window_warning_iff_short():
    si = kx.DampedOscillator(tau2=3.032e-12)
    with pytest.warns(kx.RamanWindowWarning):
        check_raman_window(si, kx.Grid(1024, 20e-12, 1550e-9))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_raman_window(si, kx.Grid(1024, 40e-12, 1550e-9))
        check_raman_window(
            kx.SampledRaman(samples=np.zeros(4), dt=1.0, fraction=0.1), GRID
        )

        @jax.jit
        def f(r):
            check_raman_window(r, kx.Grid(1024, 20e-12, 1550e-9))
            return r.tau2

        f(si)


def test_no_raman_transfer_skips_the_convolution():
    rng = np.random.default_rng(1)
    s = rng.normal(size=256) + 1j * rng.normal(size=256)
    om = np.asarray(kx.Grid(256, 1e-12, 1550e-9).offset_omega)
    kw = {"gamma": 0.1 + 0.02j, "tau_shock": 1e-15, "offset_omega": om}
    none = nonlinear_operator(s, fraction=None, raman_transfer=None, **kw)
    zero = nonlinear_operator(s, fraction=0.0, raman_transfer=np.ones(256), **kw)
    # R: the same mathematics with and without a (vanishing) convolution term;
    # a few FFTs, $\varepsilon\log_2N$ each, times 10, relative to the peak.
    assert np.max(np.abs(none - zero)) < 1e-14 * np.max(np.abs(zero))
