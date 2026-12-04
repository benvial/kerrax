r"""The plan-then-replay machinery shared by the GNLSE and slow-time evolution.

The evolution variable is a position :math:`z` (m) or a time :math:`t` (s); an
:class:`Axis` names it in every message. Nothing here knows the equation: the
medium comes from a static builder callable ``build(params, grid)``, so one
jitted plan-and-replay serves every caller, and a new equation only supplies a
builder (a module-level function, so the jit cache key is stable).
"""

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax
from jax.core import Tracer
from jax.typing import ArrayLike

from kerrax import _planner
from kerrax._grid import Grid
from kerrax._replay import replay
from kerrax._steppers import Medium
from kerrax.errors import PropagationError

if TYPE_CHECKING:
    from kerrax._propagate import SolverOptions, StepSchedule

_EPS = float(np.finfo(np.float64).eps)


class Axis(NamedTuple):
    """How a message speaks of the evolution variable."""

    symbol: str  # "z" or "t"
    unit: str  # "m" or "s"
    singular: str  # "position" or "time"
    plural: str  # "positions" or "times"
    remedy_noun: str  # "positions" or "values": "add z positions", "add t values"
    last: str  # what the last entry is: "the length", "the end time"
    frame: str  # where it is measured: "along the waveguide"
    check: str  # what to inspect for NaN or overflow


Z_AXIS = Axis(
    symbol="z",
    unit="m",
    singular="position",
    plural="positions",
    remedy_noun="positions",
    last="the length",
    frame="along the waveguide",
    check="the input envelope and the waveguide",
)
T_AXIS = Axis(
    symbol="t",
    unit="s",
    singular="time",
    plural="times",
    remedy_noun="values",
    last="the end time",
    frame="from the input field",
    check="the input field, the resonator, the pump and any detuning scan",
)

Planned = tuple[Array, Array, Array, Array, Array, Array]


def _checked_positions(values: ArrayLike, axis: Axis) -> Array:
    arr = jnp.asarray(values, dtype=jnp.float64)
    s = axis.symbol
    if arr.ndim > 1:
        raise ValueError(
            f"{s} must be a scalar or a 1-D array of {axis.plural} in {axis.unit}, "
            f"got shape {arr.shape}."
        )
    arr = jnp.atleast_1d(arr)
    if arr.shape[0] == 0:
        raise ValueError(
            f"{s} must hold at least one {axis.singular} ({axis.last}, in {axis.unit})."
        )
    if not isinstance(arr, Tracer):
        v = np.asarray(arr)
        if not np.all(np.isfinite(v)) or np.any(v < 0) or np.any(np.diff(v) < 0):
            raise ValueError(
                f"{s} must be finite, non-negative and nondecreasing "
                f"({axis.plural} in {axis.unit} {axis.frame}; the last one is "
                f"{axis.last})."
            )
    return arr


def _check_schedule(
    schedule: "StepSchedule", options: "SolverOptions", zs: Array, axis: Axis
):
    if schedule.method != options.method:
        raise ValueError(
            f"the schedule was built for method {schedule.method!r} but "
            f"options.method is {options.method!r}."
        )
    want = (zs.shape[0], options.max_steps)
    if schedule.fractions.shape != want:
        raise ValueError(
            f"schedule.fractions has shape {schedule.fractions.shape}, expected "
            f"(len({axis.symbol}), options.max_steps) = {want}."
        )


def _poison(spectra: Array, failed: Array, inputs: Any) -> Array:
    r"""NaN where ``failed``, in the value and in every derivative.

    The product with a NaN mask is not enough. A replay with every slot skipped (a
    plan without an accepted step) never touches the medium, so reverse mode has no
    path from the mask to the medium and returns zeros, as do the second derivatives
    of a loss linear in the field. The added term, NaN times
    :math:`\cos\big(\sum_i x_i\big)` over the real and imaginary parts of all the
    inputs, is that path: every derivative of a cosine, of any order, exists and
    depends on every input. A cosine is also bounded, so where nothing failed the
    term is exactly zero, with zero derivatives.

    Args:
        spectra: The replayed spectra, ``(m, N)``.
        failed: Where they are not valid, bool, broadcastable to ``spectra``.
        inputs: Pytree of the differentiable inputs of the replay.
    """
    # The mask multiplies (it is linear in the spectra), because a `where` would
    # send a zero cotangent to the failed entries in reverse mode.
    masked = spectra * jnp.where(failed, jnp.nan, 1.0)
    phase = sum(
        jnp.sum(jnp.real(x)) + jnp.sum(jnp.imag(x))
        for x in jax.tree_util.tree_leaves(inputs)
    )
    return masked + jnp.where(failed, jnp.nan, 0.0) * jnp.cos(phase)


@functools.partial(jax.custom_jvp, nondiff_argnums=(5,))
def _field(  # noqa: PLR0917 (custom_jvp wants positional arguments)
    spectrum0: Array,
    segment_lengths: Array,
    medium: Medium,
    fractions: Array,
    planned: Array,
    method: str,
) -> Array:
    """The planner's own field; differentiation replays the frozen schedule.

    A call that is not differentiated costs one pass (the planner's), a
    derivative costs the planner plus the replay. The planner's field and the
    replay's agree to round-off, not bitwise.
    """
    del spectrum0, segment_lengths, medium, fractions, method
    return planned


@_field.defjvp
def _field_jvp(method, primals, tangents):
    spectrum0, segment_lengths, medium, fractions, planned = primals
    t_spectrum0, t_lengths, t_medium = tangents[:3]
    # where the planner failed its field is NaN; so is every derivative
    failed = ~jnp.isfinite(planned)
    _, tangent = jax.jvp(
        lambda s, d, m: _poison(replay(s, d, fractions, m, method), failed, (s, d, m)),
        (spectrum0, segment_lengths, medium),
        (t_spectrum0, t_lengths, t_medium),
    )
    # The primal output is the rule's own call, not `planned`: `planned` comes
    # from the planner under `stop_gradient`, so an outer derivative would see a
    # constant field wherever the primal enters downstream (for f(A), the
    # f''(A) dA dA terms are lost); the tangent itself is differentiated
    # correctly. `_field` keeps the output attached to this rule, which an outer
    # derivative differentiates again; its value is `planned`.
    field = _field(spectrum0, segment_lengths, medium, fractions, planned, method)
    return field, tangent


def _failure_message(
    code: int, segment: int, zs: np.ndarray, max_steps: int, axis: Axis
) -> str:
    start = float(zs[segment - 1]) if segment > 0 else 0.0
    end = float(zs[segment])
    s, u = axis.symbol, axis.unit
    where = f"segment {segment} ({s} from {start:.6g} {u} to {end:.6g} {u})"
    if code == _planner.DECREASING:
        return (
            f"{s} decreases at {where}: the propagation {axis.plural} must be "
            "nondecreasing."
        )
    if code == _planner.INVALID_Z:
        return (
            f"{s} is negative or not finite at {where}: the propagation "
            f"{axis.plural} must be finite, non-negative and nondecreasing."
        )
    cause = {
        _planner.BUDGET: f"the step budget max_steps={max_steps} ran out in {where}",
        _planner.FLOOR: f"the step size reached its floor in {where}",
        _planner.NON_FINITE: f"the error estimate is not finite in {where}",
    }[code]
    remedy = (
        f"Raise max_steps, loosen rtol, or add {s} {axis.remedy_noun} to split "
        "the segment"
    )
    if code == _planner.NON_FINITE:
        remedy += f"; check {axis.check} for NaN or overflow"
    return f"{cause}. {remedy}."


def _raise_on_failure(code, segment, zs, max_steps, axis: Axis):
    if int(code) != _planner.OK:
        raise PropagationError(
            _failure_message(int(code), int(segment), np.asarray(zs), max_steps, axis)
        )


@functools.partial(
    jax.jit,
    static_argnames=("grid", "method", "max_steps", "callback", "build", "axis"),
)
def plan_and_replay(
    envelope: Array,
    params: Any,
    zs: Array,
    rtol: Array,
    atol: Array,
    *,
    grid: Grid,
    method: str,
    max_steps: int,
    callback: bool,
    build: Callable[[Any, Grid], Medium],
    axis: Axis,
) -> Planned:
    """Plan the accepted steps, then return the field on that schedule.

    Args:
        envelope: Initial field on the grid, ``(N,)`` complex.
        params: Pytree handed to ``build`` (the differentiable parameters).
        zs: Snapshot positions or times, ``(m,)``, from 0.
        rtol: Relative tolerance.
        atol: Absolute floor.
        grid: The grid (static).
        method: ``"rk4ip"`` or ``"split_step"``.
        max_steps: Slots per segment.
        callback: Raise a ``PropagationError`` from a callback on failure
            (traced ``throw=True``).
        build: Static callable ``build(params, grid) -> Medium``.
        axis: Message labels (static).

    Returns:
        The snapshots as fields ``(m, N)``, the fractions, the accepted and
        rejected counts, the failure code and the failing segment.
    """
    medium = build(params, grid)
    spectrum0 = jnp.fft.ifft(envelope)
    dz = jnp.diff(zs, prepend=0.0)
    p = _planner.plan(
        spectrum0,
        zs,
        medium,
        method,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
    )
    if callback:
        jax.debug.callback(
            functools.partial(_raise_on_failure, axis=axis),
            p.code,
            p.segment,
            zs,
            max_steps,
        )
    spectra = _field(spectrum0, dz, medium, p.fractions, p.snapshots, method)
    fields = jnp.fft.fft(spectra, axis=-1)
    return fields, p.fractions, p.accepted, p.rejected, p.code, p.segment


def run_planned(
    envelope: Array,
    params: Any,
    grid: Grid,
    zs: Array,
    options: "SolverOptions",
    *,
    build: Callable[[Any, Grid], Medium],
    axis: Axis,
) -> Planned:
    """Plan and replay with the options; raise a ``PropagationError`` on failure.

    Returns what :func:`plan_and_replay` returns. Traced, a failure surfaces
    from a callback; eagerly it is raised here as a plain exception.
    """
    traced = any(
        isinstance(leaf, Tracer)
        for leaf in jax.tree_util.tree_leaves((envelope, params, zs))
    )
    out = plan_and_replay(
        envelope,
        params,
        zs,
        jnp.asarray(options.rtol, dtype=jnp.float64),
        jnp.asarray(options.atol, dtype=jnp.float64),
        grid=grid,
        method=options.method,
        max_steps=options.max_steps,
        callback=traced and options.throw,
        build=build,
        axis=axis,
    )
    code, segment = out[4], out[5]
    if not traced and options.throw and int(code) != _planner.OK:
        raise PropagationError(
            _failure_message(
                int(code), int(segment), np.asarray(zs), options.max_steps, axis
            )
        )
    return out


def _bad_segments(fractions: Array, zs: Array) -> Array:
    r"""Which segments a schedule does not cover, ``(m,)`` bool.

    A segment of positive length is covered when its fractions lie in :math:`[0,1]`
    and sum to one. The sum of :math:`K` fractions :math:`h_k/\Delta z` and of the
    clipped last one carries the rounding of each division, :math:`\varepsilon/2`, and
    of each running position :math:`z+h_k`, :math:`\varepsilon z_j/(2\Delta z_j)` in
    units of the segment; with :math:`K+1` terms and a factor two of margin the bound is
    :math:`(K+1)\varepsilon(1+z_j/\Delta z_j)`. A zero-length segment takes no
    step whatever its fractions. A decreasing or non-finite position is bad.
    """
    n_slots = fractions.shape[1]
    dz = jnp.diff(zs, prepend=0.0)
    safe = jnp.where(dz > 0, dz, 1.0)
    tol = (n_slots + 1) * _EPS * (1.0 + jnp.abs(zs) / safe)
    in_range = jnp.all(
        (fractions >= -tol[:, None]) & (fractions <= 1.0 + tol[:, None]), axis=1
    )
    covered = jnp.abs(jnp.sum(fractions, axis=1) - 1.0) <= tol
    return ~(in_range & (dz >= 0) & ((dz == 0) | covered))


def _schedule_message(
    bad: np.ndarray, fractions: np.ndarray, zs: np.ndarray, axis: Axis
) -> str:
    j = int(np.argmax(bad))
    s, u = axis.symbol, axis.unit
    return (
        f"the schedule does not cover segment {j} ({s} from "
        f"{float(zs[j - 1]) if j else 0.0:.6g} {u} to {float(zs[j]):.6g} {u}): its "
        f"fractions must lie in [0, 1] and sum to 1, but they sum to "
        f"{float(np.sum(fractions[j])):.6g}. A schedule from a failed run "
        "(success False) is truncated: rerun the plan with a larger max_steps."
    )


def _raise_on_bad_schedule(bad, fractions, zs, axis: Axis):
    bad = np.asarray(bad)
    if bad.any():
        raise PropagationError(
            _schedule_message(bad, np.asarray(fractions), np.asarray(zs), axis)
        )


def run_replayed(
    envelope: Array,
    params: Any,
    grid: Grid,
    zs: Array,
    *,
    options: "SolverOptions",
    schedule: "StepSchedule",
    build: Callable[[Any, Grid], Medium],
    axis: Axis,
) -> tuple[Array, Array]:
    """Replay a given schedule: the fields ``(m, N)`` and the success flag.

    Raises:
        ValueError: concrete schedule that does not cover its segments.
    """
    # the schedule is data: no gradient flows into it
    fractions = lax.stop_gradient(schedule.fractions)
    bad = _bad_segments(fractions, zs)
    traced = isinstance(bad, Tracer)
    if not traced and bool(np.any(np.asarray(bad))):
        raise ValueError(
            _schedule_message(
                np.asarray(bad), np.asarray(fractions), np.asarray(zs), axis
            )
        )
    medium = build(params, grid)
    dz = jnp.diff(zs, prepend=0.0)
    spectrum0 = jnp.fft.ifft(envelope)
    spectra = replay(spectrum0, dz, fractions, medium, options.method)
    if traced:
        if options.throw:
            jax.debug.callback(
                functools.partial(_raise_on_bad_schedule, axis=axis),
                bad,
                fractions,
                zs,
            )
        # a truncated field is NaN from its first bad segment on
        failed = jnp.cumsum(bad) > 0
        spectra = _poison(spectra, failed[:, None], (spectrum0, dz, medium))
    return jnp.fft.fft(spectra, axis=-1), ~jnp.any(bad)
