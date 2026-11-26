"""Propagation of an envelope along a waveguide."""

import dataclasses
import functools
import operator
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax
from jax.core import Tracer
from jax.typing import ArrayLike

from kerrax import _planner
from kerrax._grid import Grid
from kerrax._precision import _check_x64
from kerrax._pytree import register_fields
from kerrax._raman import check_raman_window
from kerrax._replay import replay
from kerrax._steppers import METHODS, Medium
from kerrax._tabulated import Tabulated
from kerrax._waveguide import Waveguide
from kerrax.errors import PropagationError

_METHODS = tuple(METHODS)
_EPS = float(np.finfo(np.float64).eps)


def _scalar_float(name: str, value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real scalar, got {value!r}.") from exc


def _whole_number(name: str, value) -> int:
    """An int from an int, a NumPy integer or a float with an integral value."""
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.number
    ):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    try:
        return operator.index(value)
    except TypeError:
        pass
    try:
        as_float = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be an integer, got {value!r}.") from exc
    if not as_float.is_integer():
        raise ValueError(f"{name} must be a whole number, got {value!r}.")
    return int(as_float)


@dataclass(frozen=True, kw_only=True)
class SolverOptions:
    r"""Numerical knobs of :func:`propagate`.

    Args:
        method: ``"rk4ip"`` (fourth order, embedded third-order error
            estimate) or ``"split_step"`` (symmetric second-order split step
            with an RK4 nonlinear substep, error by step doubling).
        rtol: Relative tolerance of the per-step local error, measured against
            the field's $\ell^2$ norm.
        atol: Absolute floor of the same norm, in $\sqrt{\mathrm W}$.
        max_steps: Accepted-step slots per segment between two ``z``
            positions. It is the replay's static shape and sets the reverse
            memory: about $(m+\mathtt{max\_steps})N$ complex numbers for $m$
            snapshots on $N$ points.
        throw: Raise when the step budget is exhausted (``True``), or return
            NaN snapshots from the failing segment on (``False``).

    Raises:
        ValueError: ``rtol`` not positive, negative ``atol``, ``max_steps``
            below one or not a whole number, or an unknown ``method``.
        TypeError: ``throw`` not a bool, or a non-scalar or non-numeric
            ``rtol``, ``atol`` or ``max_steps``.
    """

    method: Literal["rk4ip", "split_step"] = "rk4ip"
    rtol: float = 1e-6
    atol: float = 0.0
    max_steps: int = 4096
    throw: bool = True

    def __post_init__(self):
        if self.method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}, got {self.method!r}.")
        # plain Python values, so that the options are hashable (a jit key)
        rtol, atol = _scalar_float("rtol", self.rtol), _scalar_float("atol", self.atol)
        if not rtol > 0:
            raise ValueError(f"rtol must be positive, got {self.rtol!r}.")
        if not atol >= 0:
            raise ValueError(f"atol must be zero or positive, got {self.atol!r}.")
        max_steps = _whole_number("max_steps", self.max_steps)
        if max_steps < 1:
            raise ValueError(f"max_steps must be an integer >= 1, got {max_steps!r}.")
        if not isinstance(self.throw, bool | np.bool_):
            raise TypeError(f"throw must be a bool, got {self.throw!r}.")
        for name, value in (
            ("rtol", rtol),
            ("atol", atol),
            ("max_steps", max_steps),
            ("throw", bool(self.throw)),
        ):
            object.__setattr__(self, name, value)

    def replace(self, **changes) -> "SolverOptions":
        """A copy with some fields changed (re-validated)."""
        return dataclasses.replace(self, **changes)


register_fields(SolverOptions, ())


@dataclass(frozen=True, kw_only=True)
class StepSchedule:
    r"""The accepted steps of a propagation, as fractions of its segments.

    Slot $k$ of segment $j$ is a step of length $h=s_{jk}(z_j-z_{j-1})$ with
    $z_{-1}=0$; zero entries are padding. A schedule can be passed back to
    :func:`propagate` to replay it: tolerances are then ignored and the result
    is the exact discrete scheme on that schedule, which is what a gradient or
    a batch sharing one plan wants.

    Args:
        fractions: $s_{jk}\in[0,1]$, shape ``(m, max_steps)``.
        accepted: Accepted steps per segment, shape ``(m,)``.
        rejected: Rejected trial steps per segment, shape ``(m,)``.
        method: The scheme the fractions belong to.
    """

    fractions: Array
    accepted: Array
    rejected: Array
    method: str = "rk4ip"

    def __post_init__(self):
        if self.method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}, got {self.method!r}.")
        fr = jnp.asarray(self.fractions, dtype=jnp.float64)
        if fr.ndim != 2:
            raise ValueError(
                f"fractions must have shape (segments, max_steps), got {fr.shape}."
            )
        object.__setattr__(self, "fractions", fr)
        for name in ("accepted", "rejected"):
            v = jnp.asarray(getattr(self, name))
            if v.shape != fr.shape[:1]:
                raise ValueError(
                    f"{name} must have shape ({fr.shape[0]},), got {v.shape}."
                )
            object.__setattr__(self, name, v)

    def replace(self, **changes) -> "StepSchedule":
        """A copy with some fields changed (re-validated)."""
        return dataclasses.replace(self, **changes)


register_fields(StepSchedule, ("fractions", "accepted", "rejected"))


def _band_of(waveguide: Waveguide) -> tuple[float, float] | None:
    bands = [
        t.band
        for t in (waveguide.dispersion, waveguide.alpha)
        if isinstance(t, Tabulated)
    ]
    if not bands:
        return None
    return (max(b[0] for b in bands), min(b[1] for b in bands))


@dataclass(frozen=True, kw_only=True)
class PropagationResult:
    r"""Snapshots of a propagation.

    Attributes:
        z: Snapshot positions in m, ``(m,)``.
        envelope: $A(z_j,T_n)$ in $\sqrt{\mathrm W}$, ``(m, N)`` complex128.
        grid: The grid it was computed on.
        schedule: The accepted steps (replayable).
        success: 0-d bool, ``False`` if the step budget ran out
            (``throw=False`` only; otherwise it raises).
        dispersion_band: $(\omega_\min,\omega_\max)$ in rad/s, the
            intersection of the bands of the tabulated dispersion and loss, or
            ``None`` when neither is tabulated.
    """

    z: Array
    envelope: Array
    grid: Grid
    schedule: StepSchedule
    success: Array
    dispersion_band: tuple[float, float] | None = None

    def replace(self, **changes) -> "PropagationResult":
        """A copy with some fields changed."""
        return dataclasses.replace(self, **changes)

    def __repr__(self) -> str:
        z = self.z
        span = (
            "<traced>"
            if isinstance(z, Tracer)
            else f"{float(z[0]):.6g} to {float(z[-1]):.6g}"
        )
        flag = "<traced>" if isinstance(self.success, Tracer) else bool(self.success)
        return (
            f"PropagationResult(z={span} m ({z.shape[0]} snapshots), "
            f"envelope=shape {tuple(self.envelope.shape)} in sqrt(W), "
            f"schedule={self.schedule.fractions.shape[1]} slots per segment, "
            f"success={flag}, grid={self.grid!r})"
        )

    @property
    def spectrum(self) -> Array:
        r"""$\tilde A(\Omega_k)$ in $\sqrt{\mathrm W}\,$s, natural FFT order."""
        return self.grid.to_spectrum(self.envelope)

    @property
    def power(self) -> Array:
        r"""$|A|^2$ in W, ``(m, N)``."""
        return jnp.abs(self.envelope) ** 2

    @property
    def energy(self) -> Array:
        r"""$\sum_n|A_n|^2\Delta t$ in J, ``(m,)``."""
        return jnp.sum(self.power, axis=-1) * self.grid.dt

    @property
    def energy_spectral_density(self) -> Array:
        r"""$|\tilde A|^2$ in J/Hz, ``(m, N)``."""
        return jnp.abs(self.spectrum) ** 2

    @property
    def n_steps(self) -> Array:
        """Total number of accepted steps (0-d integer)."""
        return jnp.sum(self.schedule.accepted)

    @property
    def energy_outside_band(self) -> Array | None:
        r"""Fraction of the energy at $\omega_k$ outside the tabulated band.

        ``(m,)``, or ``None`` without a table. A table is continued by its
        edge slope outside its band, so this is the validity signal of a run.
        """
        if self.dispersion_band is None:
            return None
        lo, hi = self.dispersion_band
        om = self.grid.omega
        outside = jnp.asarray((om < lo) | (om > hi))
        esd = self.energy_spectral_density
        return jnp.sum(jnp.where(outside, esd, 0.0), axis=-1) / jnp.sum(esd, axis=-1)


register_fields(PropagationResult, ("z", "envelope", "schedule", "success"))


def _medium(waveguide: Waveguide, grid: Grid) -> Medium:
    gamma = waveguide._gamma_at_carrier(grid)  # noqa: SLF001 (same package)
    raman = waveguide.raman
    shock = waveguide.shock_time
    if shock is None:
        shock = jnp.asarray(1.0 / grid.omega0)
    return Medium(
        linear=waveguide.linear_operator(grid),
        gamma=jnp.asarray(gamma, dtype=jnp.complex128),
        fraction=None if raman is None else jnp.asarray(raman.fraction),
        raman_transfer=None if raman is None else raman.transfer_function(grid),
        tau_shock=jnp.asarray(shock, dtype=jnp.float64),
        offset_omega=jnp.asarray(grid.offset_omega),
    )


def _checked_z(z: ArrayLike) -> Array:
    arr = jnp.asarray(z, dtype=jnp.float64)
    if arr.ndim > 1:
        raise ValueError(
            "z must be a scalar or a 1-D array of positions in m, got shape "
            f"{arr.shape}."
        )
    arr = jnp.atleast_1d(arr)
    if arr.shape[0] == 0:
        raise ValueError("z must hold at least one position (the length, in m).")
    if not isinstance(arr, Tracer):
        v = np.asarray(arr)
        if not np.all(np.isfinite(v)) or np.any(v < 0) or np.any(np.diff(v) < 0):
            raise ValueError(
                "z must be finite, non-negative and nondecreasing (positions in "
                "m along the waveguide; the last one is the length)."
            )
    return arr


def _check_schedule(schedule: StepSchedule, options: SolverOptions, zs: Array):
    if schedule.method != options.method:
        raise ValueError(
            f"the schedule was built for method {schedule.method!r} but "
            f"options.method is {options.method!r}."
        )
    want = (zs.shape[0], options.max_steps)
    if schedule.fractions.shape != want:
        raise ValueError(
            f"schedule.fractions has shape {schedule.fractions.shape}, expected "
            f"(len(z), options.max_steps) = {want}."
        )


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
    _, tangent = jax.jvp(
        lambda s, d, m: replay(s, d, fractions, m, method),
        (spectrum0, segment_lengths, medium),
        (t_spectrum0, t_lengths, t_medium),
    )
    # Where the planner failed its field is NaN; so is the derivative. The mask
    # multiplies (it is linear in the tangent), because a `where` is affine and
    # reverse mode would transpose it to a zero cotangent.
    tangent = tangent * jnp.where(jnp.isfinite(planned), 1.0, jnp.nan)
    return planned, tangent


def _failure_message(code: int, segment: int, zs: np.ndarray, max_steps: int) -> str:
    start = float(zs[segment - 1]) if segment > 0 else 0.0
    end = float(zs[segment])
    where = f"segment {segment} (z from {start:.6g} m to {end:.6g} m)"
    if code == _planner.DECREASING:
        return (
            f"z decreases at {where}: the propagation positions must be nondecreasing."
        )
    if code == _planner.INVALID_Z:
        return (
            f"z is negative or not finite at {where}: the propagation positions "
            "must be finite, non-negative and nondecreasing."
        )
    cause = {
        _planner.BUDGET: f"the step budget max_steps={max_steps} ran out in {where}",
        _planner.FLOOR: f"the step size reached its floor in {where}",
        _planner.NON_FINITE: f"the error estimate is not finite in {where}",
    }[code]
    remedy = "Raise max_steps, loosen rtol, or add z positions to split the segment"
    if code == _planner.NON_FINITE:
        remedy += "; check the input envelope and the waveguide for NaN or overflow"
    return f"{cause}. {remedy}."


def _raise_on_failure(code, segment, zs, max_steps):
    if int(code) != _planner.OK:
        raise PropagationError(
            _failure_message(int(code), int(segment), np.asarray(zs), max_steps)
        )


@functools.partial(jax.jit, static_argnames=("grid", "method", "max_steps", "callback"))
def _plan_and_replay(
    envelope, waveguide, zs, rtol, atol, *, grid, method, max_steps, callback
):
    medium = _medium(waveguide, grid)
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
        jax.debug.callback(_raise_on_failure, p.code, p.segment, zs, max_steps)
    spectra = _field(spectrum0, dz, medium, p.fractions, p.snapshots, method)
    schedule = StepSchedule(
        fractions=p.fractions, accepted=p.accepted, rejected=p.rejected, method=method
    )
    return jnp.fft.fft(spectra, axis=-1), schedule, p.code, p.segment


def _propagate_planned(
    envelope: Array, waveguide: Waveguide, grid: Grid, zs: Array, options: SolverOptions
) -> PropagationResult:
    traced = any(
        isinstance(leaf, Tracer)
        for leaf in jax.tree_util.tree_leaves((envelope, waveguide, zs))
    )
    # Traced, a failure can only surface from a callback; eagerly the result is
    # inspected here and raised as a plain exception.
    env, schedule, code, segment = _plan_and_replay(
        envelope,
        waveguide,
        zs,
        jnp.asarray(options.rtol, dtype=jnp.float64),
        jnp.asarray(options.atol, dtype=jnp.float64),
        grid=grid,
        method=options.method,
        max_steps=options.max_steps,
        callback=traced and options.throw,
    )
    if not traced and options.throw and int(code) != _planner.OK:
        raise PropagationError(
            _failure_message(int(code), int(segment), np.asarray(zs), options.max_steps)
        )
    return PropagationResult(
        z=zs,
        envelope=env,
        grid=grid,
        schedule=schedule,
        success=code == _planner.OK,
        dispersion_band=_band_of(waveguide),
    )


def _bad_segments(fractions: Array, zs: Array) -> Array:
    r"""Which segments a schedule does not cover, ``(m,)`` bool.

    A segment of positive length is covered when its fractions lie in $[0,1]$
    and sum to one. The sum of $K$ fractions $h_k/\Delta z$ and of the clipped
    last one carries the rounding of each division, $\varepsilon/2$, and of
    each running position $z+h_k$, $\varepsilon z_j/(2\Delta z_j)$ in units of
    the segment; with $K+1$ terms and a factor two of margin the bound is
    $(K+1)\varepsilon(1+z_j/\Delta z_j)$. A zero-length segment takes no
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


def _schedule_message(bad: np.ndarray, fractions: np.ndarray, zs: np.ndarray) -> str:
    j = int(np.argmax(bad))
    return (
        f"the schedule does not cover segment {j} (z from "
        f"{float(zs[j - 1]) if j else 0.0:.6g} m to {float(zs[j]):.6g} m): its "
        f"fractions must lie in [0, 1] and sum to 1, but they sum to "
        f"{float(np.sum(fractions[j])):.6g}. A schedule from a failed run "
        "(success False) is truncated: rerun the plan with a larger max_steps."
    )


def _raise_on_bad_schedule(bad, fractions, zs):
    bad = np.asarray(bad)
    if bad.any():
        raise PropagationError(
            _schedule_message(bad, np.asarray(fractions), np.asarray(zs))
        )


def _propagate_replayed(
    envelope: Array,
    waveguide: Waveguide,
    grid: Grid,
    zs: Array,
    *,
    options: SolverOptions,
    schedule: StepSchedule,
) -> PropagationResult:
    # the schedule is data: no gradient flows into it
    fractions = lax.stop_gradient(schedule.fractions)
    bad = _bad_segments(fractions, zs)
    traced = isinstance(bad, Tracer)
    if not traced and bool(np.any(np.asarray(bad))):
        raise ValueError(
            _schedule_message(np.asarray(bad), np.asarray(fractions), np.asarray(zs))
        )
    medium = _medium(waveguide, grid)
    dz = jnp.diff(zs, prepend=0.0)
    spectra = replay(jnp.fft.ifft(envelope), dz, fractions, medium, options.method)
    if traced:
        if options.throw:
            jax.debug.callback(_raise_on_bad_schedule, bad, fractions, zs)
        # a truncated field is NaN from its first bad segment on (a product,
        # which transposes to a NaN cotangent instead of a silent zero)
        poisoned = jnp.cumsum(bad) > 0
        spectra = spectra * jnp.where(poisoned, jnp.nan, 1.0)[:, None]
    return PropagationResult(
        z=zs,
        envelope=jnp.fft.fft(spectra, axis=-1),
        grid=grid,
        schedule=schedule,
        success=~jnp.any(bad),
        dispersion_band=_band_of(waveguide),
    )


def propagate(
    envelope: ArrayLike,
    waveguide: Waveguide,
    grid: Grid,
    *,
    z: ArrayLike,
    options: SolverOptions | None = None,
    schedule: StepSchedule | None = None,
) -> PropagationResult:
    r"""Propagate an envelope along a waveguide and return snapshots.

    Solves $\partial_zA=\hat DA+\hat N(A)$ in the frame moving at the group
    delay of the carrier, with the conventions of :mod:`kerrax.conventions`.

    Args:
        envelope: Input $A(0,T_n)$ in $\sqrt{\mathrm W}$, shape ``(N,)``.
        waveguide: The waveguide.
        grid: The grid; its carrier must match the waveguide's.
        z: Snapshot positions in m, a scalar or a nondecreasing 1-D array;
            the last entry is the propagation length. A leading 0 returns the
            input.
        options: Numerical options (default :class:`SolverOptions`).
        schedule: The steps to take, shaped ``(len(z), options.max_steps)``
            and of the same method.

    Returns:
        The :class:`PropagationResult`.

    Raises:
        RuntimeError: double precision was switched off after import.
        ValueError: bad envelope shape, bad ``z``, or a schedule whose method
            or shape does not match, or (concrete ``schedule`` and ``z``) a
            schedule whose fractions of a segment do not lie in $[0,1]$ and sum
            to one, such as the truncated schedule of a failed run.
        PropagationError: the planner failed (``throw=True``): step budget
            exhausted, step floor reached, non-finite error estimate, or a
            traced ``z`` that decreases or is negative or not finite, or (traced
            schedule) a schedule that does not cover its segments; with
            ``throw=False`` such a replay returns ``success=False`` and NaN from
            the first bad segment on. Eagerly this is a clean exception; under
            ``jit``, ``grad`` or ``vmap`` it is raised from a callback and
            JAX re-raises it as a ``JaxRuntimeError`` carrying the message.
    """
    _check_x64()
    options = SolverOptions() if options is None else options
    env = jnp.asarray(envelope, dtype=jnp.complex128)
    if env.shape != (grid.n_points,):
        raise ValueError(
            f"envelope must have shape ({grid.n_points},) (one value per grid "
            f"point), got {env.shape}."
        )
    zs = _checked_z(z)
    if schedule is not None:
        _check_schedule(schedule, options, zs)
    if waveguide.raman is not None:
        check_raman_window(waveguide.raman, grid)
    if schedule is None:
        return _propagate_planned(env, waveguide, grid, zs, options)
    return _propagate_replayed(
        env, waveguide, grid, zs, options=options, schedule=schedule
    )
