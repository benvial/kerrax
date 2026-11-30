"""Convergence laws of the adaptive controller and the order ladder of the steppers.

Case: the second-order soliton (Satsuma-Yajima) on the canonical 1024-point
grid, which returns to its input up to a phase after a quarter of its period.
"""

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
GRID = kx.Grid(1024, 60 * T0, 1550e-9)
WAVEGUIDE = kx.Waveguide(dispersion=jnp.asarray([B2]), gamma=GAMMA, shock_time=0.0)


def satsuma_yajima(xi, tau):
    """The N = 2 soliton in u_xi = (i/2) u_tt + i |u|^2 u."""
    return (
        4
        * (np.cosh(3 * tau) + 3 * np.exp(4j * xi) * np.cosh(tau))
        * np.exp(1j * xi / 2)
        / (np.cosh(4 * tau) + 4 * np.cosh(2 * tau) + 3 * np.cos(4 * xi))
    )


TAU = GRID.time / T0
A0 = np.sqrt(P1) * satsuma_yajima(0.0, TAU) + 0j
SNAPSHOTS = np.array([np.pi / 8, np.pi / 4, np.pi / 2])  # in xi = z / L_D
EXACT = np.array([np.sqrt(P1) * satsuma_yajima(xi, TAU) for xi in SNAPSHOTS])


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b))


def sweep(method, rtols):
    """Plan and replay eagerly at each tolerance (a tolerance is static)."""
    errors, steps = [], []
    for rtol in rtols:
        opts = kx.SolverOptions(method=method, rtol=float(rtol), max_steps=4096)  # ty: ignore[invalid-argument-type]
        res = kx.propagate(A0, WAVEGUIDE, GRID, z=SNAPSHOTS * LD, options=opts)
        errors.append(max(rel(e, x) for e, x in zip(res.envelope, EXACT, strict=True)))
        steps.append(int(res.n_steps))
    return np.array(errors), np.array(steps)


@pytest.mark.parametrize(
    ("method", "rtols", "err_band", "step_band"),
    [
        # O: the controller sets the embedded estimate to rtol * |A|; with the
        # embedded estimate ~ h^4 and the global error ~ h^4, error ~ rtol^1 and
        # steps ~ rtol^(-1/4) for RK4IP. Measured exponents 0.997 and 0.245; the
        # error band [0.9, 1.1] separates 1 from the 2/3 and 4/3 of other laws.
        ("rk4ip", 10.0 ** -np.arange(5.0, 10.0), (0.9, 1.1), (-0.30, -0.20)),
        # Split step: step-doubling difference ~ h^3 gives h ~ rtol^(1/3), global
        # error ~ h^2 ~ rtol^(2/3), steps ~ rtol^(-1/3). Measured 0.668 and
        # 0.333; the band [0.6, 0.73] separates 2/3 from 1/2 and 1.
        ("split_step", 10.0 ** -np.arange(4.0, 9.0), (0.6, 0.73), (-0.383, -0.283)),
    ],
)
def test_error_and_step_count_follow_their_power_laws(
    method, rtols, err_band, step_band
):
    errors, steps = sweep(method, rtols)
    err_exp = np.polyfit(np.log(rtols), np.log(errors), 1)[0]
    step_exp = np.polyfit(np.log(rtols), np.log(steps), 1)[0]
    assert err_band[0] < err_exp < err_band[1], (err_exp, errors)
    # step exponent: -p_ctrl +- 0.05 (measured -0.245 and -0.333)
    assert step_band[0] < step_exp < step_band[1], (step_exp, steps)
    if method == "rk4ip":
        # A: error <= 70 rtol (measured 17.6-22.7 rtol over five decades)
        assert np.all(errors <= 70 * rtols), errors / rtols
    else:
        # A: error <= 2.4 rtol^(2/3) (measured 0.77-0.79)
        assert np.all(errors <= 2.4 * rtols ** (2 / 3)), errors / rtols ** (2 / 3)


@functools.lru_cache
def fixed_runner(method: str, n_steps: int):
    @jax.jit
    def run(z):
        sched = kx.StepSchedule(
            fractions=jnp.full((1, n_steps), 1.0 / n_steps),
            accepted=jnp.full((1,), n_steps),
            rejected=jnp.zeros((1,), dtype=int),
            method=method,
        )
        opts = kx.SolverOptions(method=method, max_steps=n_steps)  # ty: ignore[invalid-argument-type]
        return kx.propagate(
            A0, WAVEGUIDE, GRID, z=z, options=opts, schedule=sched
        ).envelope[0]

    return run


@pytest.mark.parametrize(
    ("method", "counts", "lo", "hi"),
    [
        # O: e_n = C n^-p (1 + c/n + ...), so log2(e_n/e_2n) = p + O(1/n).
        # RK4IP is pre-asymptotic below n ~ 320, hence the ladder starts at 160
        # and the band reaches down to 3.6 (measured 3.79-3.98); the grid floor
        # (6e-10) stays below the error up to n = 2560. Split step is
        # asymptotic from n = 40 (measured 2.000-2.007).
        ("rk4ip", 160 * 2 ** np.arange(5), 3.6, 4.2),
        ("split_step", 40 * 2 ** np.arange(7), 1.95, 2.05),
    ],
)
def test_order_ladder_every_successive_pair(method, counts, lo, hi):
    z = np.pi / 2 * LD
    exact = A0 * np.exp(1j * np.pi / 4)  # after xi = pi/2 up to a phase
    errors = np.array([rel(fixed_runner(method, int(n))(z), exact) for n in counts])
    slopes = np.log2(errors[:-1] / errors[1:])
    assert np.all((slopes > lo) & (slopes < hi)), (slopes, errors)


# -- memory of the gradient on the supercontinuum fibre --------------------------------


def test_supercontinuum_gradient_memory_follows_the_square_root_law():
    # the examples/supercontinuum.py fibre on its 2**14 grid, and its 20000-step budget
    betas = [
        -1.1830e-26, 8.1038e-41, -9.5205e-56, 2.0737e-70, -5.3943e-85,
        1.3486e-99, -2.5495e-114, 3.0524e-129, -1.7140e-144,
    ]  # fmt: skip
    n_points, k = 2**14, 20000
    grid = kx.Grid(n_points, 12.5e-12, 835e-9)
    pulse = kx.sech_pulse(grid, peak_power=10e3, t0=28.4e-15)
    options = kx.SolverOptions(max_steps=k)

    def loss(gamma, fractions):
        fibre = kx.Waveguide(
            dispersion=jnp.asarray(betas),
            gamma=gamma,
            raman=kx.DampedOscillator(),
        )
        schedule = kx.StepSchedule(
            fractions=fractions,
            accepted=jnp.asarray([k]),
            rejected=jnp.asarray([0]),
            method="rk4ip",
        )
        res = kx.propagate(
            pulse, fibre, grid, z=0.15, options=options, schedule=schedule
        )
        return jnp.sum(jnp.abs(res.envelope[-1]) ** 2)

    spec = jax.ShapeDtypeStruct((1, k), jnp.float64)
    stats = jax.jit(jax.grad(loss)).lower(0.11, spec).compile().memory_analysis()
    if stats is None:
        pytest.skip("this backend reports no compiled memory statistics")
    fields = stats.temp_size_in_bytes / (16 * n_points)
    # R: block replay stores about n_b + B = 283 fields per segment plus the working
    # set of a step; measured 667 fields (167 MiB, jax 0.8.3) and 319 (80 MiB,
    # jax 0.12.1), bound 3 x 667 = 2001 fields = 500 MiB. A flat replay stores a
    # field per step: at least 20035 fields (5.0 GiB), 10 x over the bound.
    assert fields <= 3 * 667, fields
