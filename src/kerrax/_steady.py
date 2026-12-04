r"""Steady states of the LLE: bordered Newton-GMRES with an implicit derivative.

In the internal spectrum :math:`\tilde E=\mathrm{ifft}(E)` the stationary equation in a
frame drifting by an extra delay per round trip is

.. math::

    F_\mu=\Big[-\tfrac\theta2-i\delta_0+L\hat D(\Omega_\mu)+i(t_R-T_w)\Omega_\mu
    +iw\mu\Big]\tilde E_\mu+L\hat N_\mu(\tilde E)+\sqrt{\theta P}\,\delta_{\mu0}=0 ,

with :math:`w` the phase per mode and round trip. The unknowns are
:math:`(\mathrm{Re}\,\tilde E,\mathrm{Im}\,\tilde E,w/\alpha_\mathrm{tot})`, real, and
the translation symmetry of a localised state is removed by the pinning row
:math:`\sum_\mu\mu\,\mathrm{Im}(\bar{\tilde E}^\mathrm{ref}_\mu\tilde E_\mu)=0` against
a fixed template.
"""

import dataclasses
import functools
import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.sparse.linalg import gmres
from jax.typing import ArrayLike

from kerrax._grid import Grid
from kerrax._nonlinear import nonlinear_operator
from kerrax._observables import LineObservables, _mode_indices
from kerrax._propagate import _medium, _scalar_float, _whole_number
from kerrax._pytree import register_fields
from kerrax._resonator import (
    DetuningScan,
    Pump,
    Resonator,
    _alpha_tot,
    _check_resonator_grid,
    _delta0,
    _is_concrete,
    _round_trip_time,
    homogeneous_state,
)
from kerrax._tabulated import Tabulated
from kerrax.errors import SteadyStateError

_EPS = float(np.finfo(np.float64).eps)

# A state whose RMS spectral width is below this many modes has no translation
# mode (no soliton): its flat pinning row is replaced by "no drift". Measured
# widths are 1.7e-15 to 1.7e-13 on flat states and at least 3.8 modes on
# solitons, so the threshold has more than four decades of margin on each side.
_FLAT_WIDTH = 1e-8

# Armijo sufficient decrease and the smallest step before the line search gives up.
_ARMIJO = 1e-4
_MIN_STEP = 1e-4

# GMRES: restart length and restarts per solve; the forcing of the Newton solves
# is min(_FORCING, sqrt(residual)); the tangent and adjoint solves of the
# derivative run to this relative residual (far below the 3e-13 agreement with
# the dense oracle that the tests assert).
_RESTART = 40
_RESTARTS = 20
_FORCING = 1e-3
_DERIVATIVE_TOL = 1e-14
# A derivative solve whose achieved relative residual exceeds this is NaN. GMRES
# reaches 5.5e-16 to 3.2e-15 (tangent) and 2.7e-16 to 2.6e-14 (adjoint) on a
# Kerr ring and Raman rings (N = 32-128, zeta_0 = 4 and 7), so 1e-10 is more than
# three decades above what a converged solve achieves; a solve at 1e-10 still
# gives gradients good to about cond(J) x 1e-10 (cond(J) is 6e1-1e3 on these
# rings), far inside what a stalled solve (residuals of order 1e-3 and more)
# would give.
_DERIVATIVE_RESIDUAL = 1e-10

_BUDGET, _NON_FINITE, _STALL = 1, 2, 3
_RUNNING = -1


# ---- options and errors


@dataclass(frozen=True, kw_only=True)
class SteadyStateOptions:
    r"""Numerical knobs of :func:`steady_state`.

    Args:
        tolerance: Convergence threshold of the steady-state residual
            :math:`\|R\|_\infty/\max_\mu(|\ell_\mu\tilde E_\mu|+|L\hat N_\mu|
            +\sqrt{\theta P}\delta_{\mu0})`, dimensionless; the default is
            :math:`64` machine epsilons, about a hundred times the measured floor.
        max_iterations: Newton iterations allowed.
        throw: Raise :class:`~kerrax.SteadyStateError` on failure (``True``), or
            return ``success=False`` (``False``).

    Raises:
        ValueError: ``tolerance`` not positive and finite, or ``max_iterations``
            below one.
        TypeError: ``throw`` not a bool, or a non-numeric value.
    """

    tolerance: float = 64 * _EPS
    max_iterations: int = 50
    throw: bool = True

    def __post_init__(self):
        tol = _scalar_float("tolerance", self.tolerance)
        if not (math.isfinite(tol) and tol > 0):
            raise ValueError(
                f"tolerance must be positive and finite, got {self.tolerance!r}; "
                "the residual cannot go below a few machine epsilons."
            )
        n = _whole_number("max_iterations", self.max_iterations)
        if n < 1:
            raise ValueError(f"max_iterations must be an integer >= 1, got {n!r}.")
        if not isinstance(self.throw, bool | np.bool_):
            raise TypeError(f"throw must be a bool, got {self.throw!r}.")
        object.__setattr__(self, "tolerance", tol)
        object.__setattr__(self, "max_iterations", n)
        object.__setattr__(self, "throw", bool(self.throw))

    def replace(self, **changes) -> "SteadyStateOptions":
        """A copy with some fields changed (re-validated)."""
        return dataclasses.replace(self, **changes)


register_fields(SteadyStateOptions, ())


def _failure_message(code: int, residual: float, iterations: int, options) -> str:
    where = (
        f"after {iterations} iterations (residual {residual:.3g}, tolerance "
        f"{options.tolerance:.3g})"
    )
    guess = (
        "start from a better guess (soliton_ansatz, a time-stepped field, or the "
        "previous steady state of a continuation) or move the detuning inside the "
        "existence range of the state"
    )
    if code == _BUDGET:
        return (
            f"the Newton iteration did not converge within max_iterations="
            f"{options.max_iterations} {where}. Raise max_iterations, or {guess}."
        )
    if code == _NON_FINITE:
        return (
            f"the Newton iteration produced a non-finite value {where}. Check the "
            f"guess and the resonator for NaN or overflow, or {guess}."
        )
    return (
        f"the line search stalled {where}: no step decreases the residual. If the "
        "residual is already near machine precision, raise tolerance; otherwise "
        f"{guess}."
    )


def _raise_on_failure(code, residual, iterations, tolerance, max_iterations):
    if int(code) != 0:
        options = SteadyStateOptions(
            tolerance=float(tolerance), max_iterations=int(max_iterations)
        )
        raise SteadyStateError(
            _failure_message(int(code), float(residual), int(iterations), options)
        )


# ---- the residual


class _Ops(NamedTuple):
    """Everything the residual reads from the resonator, the pump and the grid."""

    length: Array
    lin: Array  # $\ell_\mu$ without the drift term
    gamma: Array
    fraction: Array | None
    raman_transfer: Array | None
    tau_shock: Array
    om: Array
    mu: Array
    drive: Array
    a_tot: Array


class _Template(NamedTuple):
    """The pinning template and the scales of the pinning row."""

    s: Array
    fscale: Array
    norm: Array
    flat: Array


def _operators(resonator: Resonator, pump: Pump, grid: Grid) -> _Ops:
    medium = _medium(resonator.waveguide, grid)
    tr = _round_trip_time(resonator, grid.omega0)
    delta0 = _delta0(resonator, grid, pump.detuning)
    lin = (
        resonator.length * medium.linear
        - resonator.coupling / 2
        - 1j * delta0
        + 1j * (tr - grid.time_window) * medium.offset_omega
    )
    return _Ops(
        length=resonator.length,
        lin=lin,
        gamma=medium.gamma,
        fraction=medium.fraction,
        raman_transfer=medium.raman_transfer,
        tau_shock=medium.tau_shock,
        om=medium.offset_omega,
        mu=jnp.asarray(_mode_indices(grid.n_points), dtype=jnp.float64),
        drive=jnp.sqrt(resonator.coupling * pump.power),
        a_tot=_alpha_tot(resonator, grid),
    )


def _template(s_ref: Array, mu: Array) -> _Template:
    s = jax.lax.stop_gradient(s_ref)
    norm = jnp.sqrt(jnp.sum(jnp.abs(s) ** 2))
    width = jnp.sqrt(jnp.sum(mu**2 * jnp.abs(s) ** 2))
    flat = width <= _FLAT_WIDTH * norm  # also true for an all-zero template
    return _Template(
        s=s,
        fscale=jnp.where(norm > 0, norm, 1.0),
        norm=jnp.where(flat, 1.0, width),
        flat=flat,
    )


def _width(s: Array, mu: Array) -> Array:
    """The RMS spectral width in modes (zero for an empty field)."""
    power = jnp.sum(jnp.abs(s) ** 2)
    return jnp.sqrt(jnp.sum(mu**2 * jnp.abs(s) ** 2) / jnp.where(power > 0, power, 1.0))


def _terms(ops: _Ops, s: Array, u: Array) -> tuple[Array, Array, Array]:
    r"""The linear, nonlinear and pump terms of :math:`F_\mu` at drift :math:`u`."""
    lin = ops.lin + 1j * (ops.a_tot * u) * ops.mu
    nl = ops.length * nonlinear_operator(
        s,
        gamma=ops.gamma,
        fraction=ops.fraction,
        raman_transfer=ops.raman_transfer,
        tau_shock=ops.tau_shock,
        offset_omega=ops.om,
    )
    drive = jnp.zeros(s.shape, dtype=jnp.complex128).at[0].set(ops.drive)
    return lin * s, nl, drive


def _unpack(x: Array) -> tuple[Array, Array]:
    n = (x.shape[0] - 1) // 2
    return x[:n] + 1j * x[n : 2 * n], x[2 * n]


def _residual(ops: _Ops, tmpl: _Template, flat: Array, x: Array) -> Array:
    r"""The real residual :math:`(\mathrm{Re}\,F,\mathrm{Im}\,F,\text{pinning row})`."""
    s, u = _unpack(x)
    lin, nl, drive = _terms(ops, s, u)
    f = lin + nl + drive
    pin = jnp.sum(ops.mu * jnp.imag(jnp.conj(tmpl.s) * s)) / tmpl.norm
    # a flat state has no translation mode: the row then fixes the drift to zero
    pin = jnp.where(flat, u, pin)
    row = jax.lax.stop_gradient(ops.a_tot) * tmpl.fscale * pin
    return jnp.concatenate([f.real, f.imag, row[None]])


def _relative_residual(ops: _Ops, tmpl: _Template, flat: Array, x: Array) -> Array:
    s, u = _unpack(x)
    lin, nl, drive = _terms(ops, s, u)
    size = jnp.max(jnp.abs(lin) + jnp.abs(nl) + jnp.abs(drive))
    r = jnp.max(jnp.abs(_residual(ops, tmpl, flat, x)))
    return r / jnp.where(size > 0, size, jnp.finfo(jnp.float64).tiny)


def _preconditioner(ops: _Ops, tmpl: _Template, x: Array):
    r"""The Jacobian linearised about the mean field.

    It is inverted per pair :math:`(\mu,-\mu)`.

    :math:`d_\mu=\ell_\mu+iw\mu+2i\gamma L\langle|E|^2\rangle` and
    :math:`c=i\gamma L\langle E^2\rangle` give
    :math:`x_\mu=(\bar d_{-\mu}z_\mu-c\,\bar z_{-\mu})/(d_\mu\bar d_{-\mu}-|c|^2)`;
    the drift row is scaled to the identity. It is exact for a flat state and
    linear in the residual, so it transposes.
    """
    s, u = _unpack(x)
    n = s.shape[0]
    a = jnp.fft.fft(s)
    gl = ops.gamma * ops.length
    d = ops.lin + 1j * (ops.a_tot * u) * ops.mu + 2j * gl * jnp.mean(jnp.abs(a) ** 2)
    cc = 1j * gl * jnp.mean(a**2)
    neg = (-jnp.arange(n)) % n
    dn = jnp.conj(d[neg])
    det = d * dn - jnp.abs(cc) ** 2
    row = jax.lax.stop_gradient(ops.a_tot) * tmpl.fscale

    def apply(r: Array) -> Array:
        z = r[:n] + 1j * r[n : 2 * n]
        y = (dn * z - cc * jnp.conj(z[neg])) / det
        return jnp.concatenate([y.real, y.imag, r[2 * n :] / row])

    return apply


def _solve_residual(matvec, rhs, dx):
    r"""The relative residual :math:`\|J\,dx-b\|/\|b\|` of a linear solve.

    It is 0 for :math:`b=0`.
    """
    norm = jnp.linalg.norm(rhs)
    r = jnp.linalg.norm(matvec(dx) - rhs)
    return jnp.where(norm > 0, r / jnp.where(norm > 0, norm, 1.0), 0.0)


def _norm_or_one(b):
    """The norm of ``b``, or 1 for a zero ``b`` (so scaling by it is safe)."""
    n = jnp.linalg.norm(b)
    return jnp.where(n > 0, n, 1.0)


def _scaled_checked_solve(solve_unit, apply, b):
    r"""Solve ``apply(dx) = b`` with ``b`` scaled to unit norm; NaN if above the bound.

    ``solve_unit`` solves for a right-hand side of unit norm. JAX's gmres also
    stops when the preconditioned residual is below machine epsilon in absolute
    terms, and the right-hand side of a second derivative of SI parameters
    (tangent products, e.g. :math:`1/\delta^2` with
    :math:`\delta=2.4\times10^9` rad/s) can be smaller than that, so an
    unscaled solve would return 0 or NaN. GMRES also drops its convergence flag:
    the achieved relative residual is recomputed and a solve above the bound is
    NaN, like a failed state.
    """
    size = _norm_or_one(b)
    dx = size * solve_unit(b / size)
    return dx * _converged_mask(_solve_residual(apply, b, dx))


def _converged_mask(res):
    """1 where a derivative solve met its bound, NaN where it did not (or is NaN)."""
    return jnp.where(res <= _DERIVATIVE_RESIDUAL, 1.0, jnp.nan)


def _linear_solver(ops, tmpl, flat, x, linear):
    r"""The matvec of :math:`J` at ``x`` and ``solve(rhs, tol)``.

    The solve is for :math:`J\delta=b`.
    """

    def matvec(d):
        return jax.jvp(lambda y: _residual(ops, tmpl, flat, y), (x,), (d,))[1]

    if linear == "dense":
        jac = jax.jacfwd(lambda y: _residual(ops, tmpl, flat, y))(x)
        return matvec, lambda rhs, _tol: jnp.linalg.solve(jac, rhs)
    precond = _preconditioner(ops, tmpl, x)

    def solve(rhs, tol):
        return gmres(
            matvec,
            rhs,
            tol=tol,
            atol=0.0,
            restart=_RESTART,
            maxiter=_RESTARTS,
            M=precond,
            solve_method="batched",
        )[0]

    return matvec, solve


# ---- Newton


def _newton(ops, tmpl, flat, x0, *, options, linear):
    """Newton with Armijo backtracking; returns ``(x, iterations, residual, status)``.

    ``status`` is 0 (converged), ``_NON_FINITE``, ``_STALL`` or ``_RUNNING`` when the
    budget ran out.
    """
    tol = options.tolerance

    def residual(x):
        return _relative_residual(ops, tmpl, flat, x)

    def cond(state):
        _, k, _, status = state
        return (status == _RUNNING) & (k < options.max_iterations)

    def body(state):
        x, k, res, _ = state
        r = _residual(ops, tmpl, flat, x)
        forcing = jnp.where(
            jnp.isfinite(res), jnp.minimum(_FORCING, jnp.sqrt(res)), _FORCING
        )
        _, solve = _linear_solver(ops, tmpl, flat, x, linear)
        dx = solve(-r, forcing)
        f0 = jnp.sum(r**2)

        def armijo_fails(t, fn):
            return ~(fn <= (1 - _ARMIJO * t) * f0)

        def ls_cond(c):
            t, fn = c
            return armijo_fails(t, fn) & (t / 2 >= _MIN_STEP)

        def ls_body(c):
            t = c[0] / 2
            return t, jnp.sum(_residual(ops, tmpl, flat, x + t * dx) ** 2)

        t, fn = jax.lax.while_loop(
            ls_cond, ls_body, (1.0, jnp.sum(_residual(ops, tmpl, flat, x + dx) ** 2))
        )
        bad = ~(jnp.all(jnp.isfinite(dx)) & jnp.isfinite(f0))
        stalled = armijo_fails(t, fn) & ~bad
        accept = ~bad & ~stalled
        xn = jnp.where(accept, x + t * dx, x)
        resn = jnp.where(accept, residual(xn), res)
        status = jnp.where(
            bad,
            _NON_FINITE,
            jnp.where(stalled, _STALL, jnp.where(resn <= tol, 0, _RUNNING)),
        )
        return xn, k + 1, resn, status

    res0 = residual(x0)
    status0 = jnp.where(res0 <= tol, 0, _RUNNING)
    return jax.lax.while_loop(
        cond, body, (x0, jnp.asarray(0), res0, jnp.asarray(status0))
    )


# ---- the root with its implicit derivative


@functools.partial(jax.custom_jvp, nondiff_argnums=(0, 1, 2))
def _root(grid, options, linear, x0, s_ref, resonator, pump):  # noqa: PLR0917  custom_jvp nondiff args are positional
    """The steady state :math:`x^*(q)` and the solver report.

    The report is ``[success, iterations, residual, code, flat]``.
    """
    ops = _operators(resonator, pump, grid)
    tmpl = _template(s_ref, ops.mu)
    x, k, _, status = _newton(ops, tmpl, tmpl.flat, x0, options=options, linear=linear)
    s, _ = _unpack(x)
    # a converged state with no spectral width has no translation mode, and the
    # spurious drift of the bordered system is replaced by exactly zero
    flat = tmpl.flat | (_width(s, ops.mu) <= _FLAT_WIDTH)
    x = jnp.where(flat, x.at[-1].set(0.0), x)
    res = _relative_residual(ops, tmpl, flat, x)
    code = jnp.where(status == _RUNNING, _BUDGET, status)
    aux = jnp.stack([status == 0, k, res, code, flat]).astype(jnp.float64)
    return x, aux


@_root.defjvp
def _root_jvp(grid, options, linear, primals, tangents):
    _, s_ref, resonator, pump = primals
    d_resonator, d_pump = tangents[2], tangents[3]
    x, aux = _root(grid, options, linear, *primals)
    ok = aux[0] > 0.5
    flat = aux[4] > 0.5
    ops = _operators(resonator, pump, grid)
    tmpl = _template(s_ref, ops.mu)

    def at_q(q):
        return _residual(_operators(q[0], q[1], grid), tmpl, flat, x)

    # A failed solve has no derivative: NaN multiplies the right-hand side and the
    # solution. The masks multiply (they are linear in the tangent), because a
    # `where` would transpose to a zero cotangent in reverse mode; both are needed
    # because GMRES maps a NaN right-hand side to zero in the transposed solve.
    mask = jnp.where(ok, 1.0, jnp.nan)
    rhs = -jax.jvp(at_q, ((resonator, pump),), ((d_resonator, d_pump),))[1] * mask
    matvec, solve = _linear_solver(ops, tmpl, flat, x, linear)
    if linear == "dense":
        jac = jax.jacfwd(lambda y: _residual(ops, tmpl, flat, y))(x)

        def solve_t_checked(_, b):
            return jnp.linalg.solve(jac.T, b)

        def solve_checked(_, b):
            return solve(b, _DERIVATIVE_TOL)

    else:
        precond = _preconditioner(ops, tmpl, x)
        matvec_t = jax.linear_transpose(matvec, x)
        precond_t = jax.linear_transpose(precond, x)

        def solve_t(b):
            return gmres(
                lambda d: matvec_t(d)[0],
                b,
                tol=_DERIVATIVE_TOL,
                atol=0.0,
                restart=_RESTART,
                maxiter=_RESTARTS,
                M=lambda d: precond_t(d)[0],
                solve_method="batched",
            )[0]

        def solve_checked(_, b):
            return _scaled_checked_solve(lambda u: solve(u, _DERIVATIVE_TOL), matvec, b)

        def solve_t_checked(_, b):
            return _scaled_checked_solve(solve_t, lambda d: matvec_t(d)[0], b)

    dx = jax.lax.custom_linear_solve(
        matvec, rhs, solve=solve_checked, transpose_solve=solve_t_checked
    )
    dx = dx * mask
    return (x, aux), (dx, jnp.zeros_like(aux))


# ---- the public result and solver


@dataclass(frozen=True, kw_only=True, eq=False)
class SteadyState(LineObservables):
    r"""A steady state of the LLE, with its line observables and drift.

    Args:
        field: The intracavity field :math:`E` in :math:`\sqrt{\mathrm W}`, shape
            ``(N,)``.
        grid: The grid of the solve.
        resonator: The resonator.
        pump: The pump.
        success: Whether the Newton iteration converged.
        residual: The final steady-state residual (dimensionless).
        iterations: Newton iterations used.
        drift: :math:`v`, the extra delay per round trip as a fraction of the
            round-trip time :math:`t_R`, :math:`v=-wT_w/(2\pi t_R)`; positive is slower.
            Zero for a flat state.

    A state that failed holds the last finite iterate: its ``drift`` and
    ``repetition_rate`` are finite after a failed budget or line search, and
    NaN only where the iteration produced a non-finite value from the start.
    The derivative of a failed state is NaN.
    """

    field: Array
    grid: Grid
    resonator: Resonator
    pump: Pump
    success: Array
    residual: Array
    iterations: Array
    drift: Array

    @property
    def repetition_rate(self) -> Array:
        r"""The line spacing :math:`f_\mathrm{rep}=(1-v)/T_w` of the comb in Hz.

        The delay :math:`v\,t_R` per round trip changes the spacing :math:`1/t_R` to
        :math:`1/(t_R(1+v))`, which is :math:`(1-v)/t_R` to first order in :math:`v`;
        the window :math:`T_w` stands for :math:`t_R`.
        """
        return (1.0 - self.drift) / self.grid.time_window


register_fields(
    SteadyState,
    ("field", "resonator", "pump", "success", "residual", "iterations", "drift"),
)


@functools.partial(jax.jit, static_argnames=("grid", "options", "linear", "callback"))
def _solve(guess, drift0, resonator, pump, *, grid, options, linear, callback):
    s0 = jnp.fft.ifft(jax.lax.stop_gradient(guess))
    a_tot = jax.lax.stop_gradient(_alpha_tot(resonator, grid))
    tr = jax.lax.stop_gradient(_round_trip_time(resonator, grid.omega0))
    u0 = -2 * math.pi * jax.lax.stop_gradient(drift0) * tr / (grid.time_window * a_tot)
    x0 = jnp.concatenate([s0.real, s0.imag, u0[None]])
    x, aux = _root(grid, options, linear, x0, s0, resonator, pump)
    s, u = _unpack(x)
    w = _alpha_tot(resonator, grid) * u
    drift = (
        -w * grid.time_window / (2 * math.pi * _round_trip_time(resonator, grid.omega0))
    )
    code = aux[3].astype(jnp.int32)
    iterations = aux[1].astype(jnp.int32)
    if callback:
        jax.debug.callback(
            _raise_on_failure,
            code,
            aux[2],
            iterations,
            options.tolerance,
            options.max_iterations,
        )
    return jnp.fft.fft(s), drift, aux[0] > 0.5, aux[2], iterations, code


def steady_state(
    guess: "ArrayLike | SteadyState",
    resonator: Resonator,
    grid: Grid,
    *,
    pump: Pump,
    options: SteadyStateOptions | None = None,
) -> SteadyState:
    r"""The steady state of the LLE nearest a guess, with implicit gradients.

    Solves the stationary equation of the round-trip LLE in a frame drifting by
    an unknown extra delay per round trip (the frame mismatch, odd dispersion,
    Raman and shock all enter it), by Newton iteration with an Armijo line
    search and matrix-free GMRES. A localised state is held in place by pinning
    it against the guess; a state with no spectral width (a homogeneous state)
    reports :math:`v=0` exactly. The pump-offset drift is not in the equation, as in
    :func:`evolve`.

    The result is differentiable by ``jvp``, ``grad``, ``jacfwd`` and ``jacrev``
    with respect to every leaf of ``resonator`` and ``pump``: the tangent is
    :math:`-J^{-1}\partial_qR\,\mathrm dq`, and the adjoint solves with the transposed
    Jacobian. The guess is not differentiated. A field's derivative depends on
    the pinning position; derivatives of translation-invariant observables
    (mode powers, comb power, transmission, drift) do not. The tangent of a
    failed solve is NaN. Continuation in a parameter is a loop passing each
    result as the next guess. Each GMRES solve of the derivative runs at most
    40 x 20 Krylov steps (restart length 40, 20 restarts) to a relative
    residual of :math:`10^{-14}`; a solve that ends above :math:`10^{-10}` gives a NaN
    derivative, as for a failed state, rather than a silently wrong one.

    Args:
        guess: A field :math:`E` of shape ``(N,)`` in :math:`\sqrt{\mathrm W}` (it
            starts at :math:`v=0`), or a previous :class:`SteadyState`, which seeds the
            field, the pinning template and the drift.
        resonator: The resonator.
        grid: Its grid; build it with ``resonator.grid(n_modes)``.
        pump: The pump, with a scalar detuning.
        options: :class:`SteadyStateOptions`; defaults if ``None``.

    Returns:
        A :class:`SteadyState`.

    Raises:
        ValueError: a field of the wrong shape, a grid window that differs from
            the round-trip time by :math:`1/N` or more, a table dispersion that does
            not cover the grid, or a :class:`~kerrax.DetuningScan` pump.
        SteadyStateError: the iteration failed and ``options.throw`` is true.
            Under ``jit``, ``grad`` or ``vmap`` it is raised from a callback and
            JAX re-raises it as a ``JaxRuntimeError`` carrying the message.
    """
    return _steady_state(
        guess, resonator, grid, pump=pump, options=options, linear="gmres"
    )


def _steady_state(guess, resonator, grid, *, pump, options, linear) -> SteadyState:
    options = SteadyStateOptions() if options is None else options
    if isinstance(pump.detuning, DetuningScan):
        raise ValueError(  # noqa: TRY004  a value the solver cannot take
            "steady_state needs a scalar detuning: a DetuningScan has no steady "
            "state. Pass Pump(power=..., detuning=scan.detuning[k]) for a knot, "
            "or use evolve."
        )
    if isinstance(guess, SteadyState):
        field, drift0 = guess.field, guess.drift
    else:
        field, drift0 = jnp.asarray(guess, dtype=jnp.complex128), jnp.zeros(())
    _check_resonator_grid(resonator, grid, field)
    traced = not _is_concrete((field, drift0, resonator, pump))
    out = _solve(
        field,
        jnp.asarray(drift0, dtype=jnp.float64),
        resonator,
        pump,
        grid=grid,
        # throw only decides the callback below: it is not part of the compiled solve
        options=options.replace(throw=False),
        linear=linear,
        callback=traced and options.throw,
    )
    e, drift, success, residual, iterations, code = out
    if not traced and options.throw and int(code) != 0:
        raise SteadyStateError(
            _failure_message(int(code), float(residual), int(iterations), options)
        )
    return SteadyState(
        field=e,
        grid=grid,
        resonator=resonator,
        pump=pump,
        success=success,
        residual=residual,
        iterations=iterations,
        drift=drift,
    )


def _jacobian_spectrum(state: SteadyState) -> Array:
    r"""Eigenvalues of the real :math:`2N` Jacobian of :math:`F`.

    They are in units of :math:`\alpha_\mathrm{tot}`.

    Dense and :math:`O(N^3)`: a test oracle (the flat-state closed form, stability),
    not a public output. The pinning row and the drift column are excluded.
    """
    ops = _operators(state.resonator, state.pump, state.grid)
    s = jnp.fft.ifft(state.field)
    n = s.shape[0]
    tr = _round_trip_time(state.resonator, state.grid.omega0)
    u = -2 * math.pi * state.drift * tr / (state.grid.time_window * ops.a_tot)

    def f(y):
        lin, nl, drive = _terms(ops, y[:n] + 1j * y[n:], u)
        total = lin + nl + drive
        return jnp.concatenate([total.real, total.imag])

    jac = jax.jacfwd(f)(jnp.concatenate([s.real, s.imag]))
    return jnp.linalg.eigvals(jac) / ops.a_tot


# ---- the initial field


def _beta2_at_carrier(resonator: Resonator, grid: Grid) -> Array:
    r""":math:`\beta_2` at the carrier in :math:`\mathrm{s}^2`/m.

    It is the Taylor term or the table curvature.
    """
    disp = resonator.waveguide.dispersion
    if isinstance(disp, Tabulated):
        return disp.derivative(grid.omega0, 2)
    return disp[0] if disp.shape[0] > 0 else jnp.zeros(())


def _check_ansatz(f, zeta0, beta2, d2, cos_phi0) -> None:
    """Refuse a regime with no bright soliton (concrete values)."""
    if not float(d2) > 0:
        raise ValueError(
            f"a bright soliton needs anomalous dispersion, got beta_2="
            f"{float(beta2):.4g} s^2/m (d_2={float(d2):.4g}); use beta_2 < 0."
        )
    if not float(zeta0) > 0:
        raise ValueError(
            f"the soliton ansatz needs a red detuning zeta_0 > 0, got "
            f"zeta_0={float(zeta0):.4g}."
        )
    if float(cos_phi0) > 1:
        raise ValueError(
            f"the pump f={float(f):.4g} is below the soliton floor "
            f"f >= sqrt(8 zeta_0)/pi={float(jnp.sqrt(8 * zeta0) / math.pi):.4g} "
            f"at zeta_0={float(zeta0):.4g}: raise the pump or lower the detuning."
        )


def soliton_ansatz(
    resonator: Resonator, grid: Grid, pump: Pump, *, delay: ArrayLike = 0.0
) -> Array:
    r"""The sech soliton on its homogeneous background, as an initial field.

    In normalised units (Herr et al. 2014) the field is
    :math:`\psi_\mathrm{bg}+\sqrt{2\zeta_0}\,\mathrm{sech}(\sqrt{\zeta_0/d_2}\,\phi)\,e^{i\phi_0}`
    with :math:`\psi_\mathrm{bg}` the lower homogeneous state,
    :math:`\cos\phi_0=\sqrt{8\zeta_0}/(\pi f)`, :math:`\phi_0\in[0,\pi/2]`,
    :math:`d_2=D_2/\kappa` and :math:`\phi=2\pi(\tau-\tau_0)/t_R`. It maps to SI by
    :math:`E=\psi\sqrt{\alpha_\mathrm{tot}/(L\,\mathrm{Re}\,\gamma)}`. It is a guess
    for :func:`steady_state`, not a drift guess; a bound state of several
    solitons needs a time-stepped guess.

    Args:
        resonator: The resonator.
        grid: Its grid.
        pump: The pump, with a scalar detuning.
        delay: Soliton centre :math:`\tau_0` in s on the grid's time axis.

    Returns:
        The field :math:`E` in :math:`\sqrt{\mathrm W}`, complex128, shape ``(N,)``.

    Raises:
        ValueError: on concrete values, a normal dispersion (:math:`\beta_2\ge0`),
            :math:`\zeta_0\le0`, or a pump below the soliton floor
            (:math:`\cos\phi_0>1`); or a :class:`~kerrax.DetuningScan` pump.
    """
    f, zeta0 = pump.normalised(resonator, grid)
    a_tot = _alpha_tot(resonator, grid)
    tr = _round_trip_time(resonator, grid.omega0)
    d1 = 2 * math.pi / tr
    beta2 = _beta2_at_carrier(resonator, grid)
    d2 = -resonator.length * beta2 * d1**2 / (2 * a_tot)
    cos_phi0 = jnp.sqrt(8 * zeta0) / (math.pi * f)
    if _is_concrete((resonator, pump)):
        with jax.ensure_compile_time_eval():  # a closed-over resonator in a jit trace
            _check_ansatz(f, zeta0, beta2, d2, cos_phi0)
    phi0 = jnp.arccos(cos_phi0)
    bg = homogeneous_state(resonator, grid, pump, branch="lower")[0]
    # the sech is periodised on the window so that a delay near an edge wraps
    tw = grid.time_window
    tau = jnp.asarray(grid.time) - jnp.asarray(delay)
    tau = tau - tw * jnp.round(tau / tw)
    phi = d1 * tau
    re_gamma = jnp.real(resonator.waveguide._gamma_at_carrier(grid))  # noqa: SLF001
    amp = jnp.sqrt(a_tot / (resonator.length * re_gamma))
    bump = (
        amp
        * jnp.sqrt(2 * zeta0)
        / jnp.cosh(jnp.sqrt(zeta0 / d2) * phi)
        * jnp.exp(1j * phi0)
    )
    return (bg + bump).astype(jnp.complex128)
