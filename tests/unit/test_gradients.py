"""Taylor tests of every differentiable leaf on a frozen step schedule."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kerrax as kx

T0 = 100e-15
B2 = -2e-26
GAMMA = 0.1
LD = T0**2 / abs(B2)
P1 = abs(B2) / (GAMMA * T0**2)
GRID = kx.Grid(256, 40 * T0, 1550e-9)
OMEGA = jnp.asarray(GRID.offset_omega)
WEIGHT = jnp.exp(-((OMEGA * T0 - 2.0) ** 2))
N_EPS = 6

# Schedules frozen from the planner at the base point (RK4IP rtol 1e-8, split step
# rtol 1e-6; about 250 steps each), padded to MAX_STEPS slots.
RTOL = {"rk4ip": 1e-8, "split_step": 1e-6}
MAX_STEPS = 400

X0 = {
    "gamma": jnp.asarray(GAMMA * (1 + 0.01j)),
    "beta2": jnp.asarray(B2),
    "beta3": jnp.asarray(0.1 * abs(B2) * T0),
    "alpha": jnp.asarray(0.0),
    "fraction": jnp.asarray(0.18),
    "tau1": jnp.asarray(12.2e-15),
    "tau2": jnp.asarray(32e-15),
    "shock": jnp.asarray(1 / GRID.omega0),
    "envelope": kx.sech_pulse(GRID, peak_power=4 * P1, t0=T0),
    "length": jnp.asarray(np.pi / 4 * LD),
}


def waveguide(x):
    return kx.Waveguide(
        dispersion=jnp.stack([x["beta2"], x["beta3"]]),
        gamma=x["gamma"],
        alpha=x["alpha"],
        raman=kx.DampedOscillator(
            tau1=x["tau1"], tau2=x["tau2"], fraction=x["fraction"]
        ),
        shock_time=x["shock"],
    )


def options(method):
    return kx.SolverOptions(method=method, rtol=RTOL[method], max_steps=MAX_STEPS)  # ty: ignore[invalid-argument-type]


@functools.cache
def frozen(method):
    plan = kx.propagate(
        X0["envelope"],
        waveguide(X0),
        GRID,
        z=X0["length"],
        options=options(method),
    )
    return plan.schedule


def objective(x, method):
    res = kx.propagate(
        x["envelope"],
        waveguide(x),
        GRID,
        z=x["length"],
        options=options(method),
        schedule=frozen(method),
    )
    return jnp.sum(WEIGHT * jnp.abs(jnp.fft.ifft(res.envelope[0])) ** 2) / P1


def zero_like(x):
    return jax.tree_util.tree_map(jnp.zeros_like, x)


def direction(name, v):
    d = zero_like(X0)
    d[name] = jnp.asarray(v, dtype=X0[name].dtype)
    return d


def scale_of(name, v):
    """The physical scale s_x the step sizes are relative to."""
    if name == "alpha":
        return 1.0 / float(X0["length"])  # $\alpha=0$: use the loss per length
    if name == "envelope":
        return float(jnp.linalg.norm(X0["envelope"]) / jnp.linalg.norm(v))
    if name == "gamma":  # the real and imaginary parts are separate leaves
        x = complex(X0[name])
        return abs(x.real if v == 1.0 else x.imag)
    return abs(float(X0[name]))


def tree_dot(g, d):
    """Directional derivative of a real function from jax.grad's cotangent.

    For a complex leaf jax.grad returns dJ/dx - i dJ/dy, so the derivative
    along v is Re(g v); the same expression is the plain product for reals.
    """
    return sum(
        float(jnp.sum(jnp.real(a * b)))
        for a, b in zip(
            jax.tree_util.tree_leaves(g), jax.tree_util.tree_leaves(d), strict=True
        )
    )


_rng = np.random.default_rng(0)
_window = np.exp(-((GRID.time / (3 * T0)) ** 2))
V_ENV = jnp.asarray(
    (_rng.standard_normal(GRID.n_points) + 1j * _rng.standard_normal(GRID.n_points))
    * _window
)

CASES = [
    ("gamma", 1.0),
    ("gamma", 1.0j),
    ("beta2", 1.0),
    ("beta3", 1.0),
    ("alpha", 1.0),
    ("fraction", 1.0),
    ("tau1", 1.0),
    ("tau2", 1.0),
    ("shock", 1.0),
    ("envelope", V_ENV),
    ("length", 1.0),
]


@pytest.fixture(scope="module", params=["rk4ip", "split_step"])
def compiled(request):
    """One forward (vmapped over the step sizes) and one gradient compile."""
    method = request.param
    frozen(method)  # plan eagerly: the cached schedule must not be a tracer

    @jax.jit
    @jax.vmap
    def shifted(eps, direction_tree):
        # eps is batched; the direction is the same for every element
        x = jax.tree_util.tree_map(lambda a, d: a + eps * d, X0, direction_tree)
        return objective(x, method)

    value = jax.jit(lambda x: objective(x, method))
    grad = jax.jit(jax.grad(lambda x: objective(x, method)))
    return shifted, value, grad


@pytest.mark.parametrize(
    ("name", "v"), CASES, ids=["gamma_re", "gamma_im", *[n for n, _ in CASES[2:]]]
)
def test_taylor_remainder_has_slope_two(compiled, name, v):
    shifted, value, grad = compiled
    d = direction(name, v)
    j0 = float(value(X0))
    g = grad(X0)
    dot = tree_dot(g, d)
    eps = 1e-2 * scale_of(name, v) * 2.0 ** -np.arange(N_EPS)
    batched_d = jax.tree_util.tree_map(
        lambda a: jnp.broadcast_to(a, (N_EPS, *a.shape)), d
    )
    j = np.asarray(shifted(jnp.asarray(eps), batched_d))
    r = np.abs(j - j0 - eps * dot)
    slopes = np.log2(r[:-1] / r[1:])
    # T: $J(x+\varepsilon v)=J+\varepsilon\langle g,v\rangle+O(\varepsilon^2)$ gives
    # slope 2 with the exact
    # gradient and slope 1 with a wrong one; measured 1.992-2.007 on every
    # leaf and both methods. The band [1.9, 2.1] separates 2 from 1 and 3.
    assert np.all((slopes > 1.9) & (slopes < 2.1)), slopes
