"""Propagation of an envelope along a waveguide."""

import dataclasses
import operator
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from kerrax import _planner
from kerrax._grid import Grid
from kerrax._nonlinear import _squared_modulus
from kerrax._precision import _check_x64
from kerrax._pytree import register_fields
from kerrax._raman import check_raman_window
from kerrax._steppers import METHODS, Medium
from kerrax._stepping import (
    Z_AXIS,
    _check_schedule,
    _checked_positions,
    run_planned,
    run_replayed,
)
from kerrax._tabulated import Tabulated
from kerrax._waveguide import Waveguide

_METHODS = tuple(METHODS)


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
    r"""Numerical knobs of :func:`propagate` and :func:`evolve`.

    Args:
        method: ``"rk4ip"`` (fourth order, embedded third-order error
            estimate) or ``"split_step"`` (symmetric second-order split step
            with an RK4 nonlinear substep, error by step doubling).
        rtol: Relative tolerance of the per-step local error, measured against
            the field's :math:`\ell^2` norm.
        atol: Absolute floor of the same norm, in :math:`\sqrt{\mathrm W}`.
        max_steps: Accepted-step slots per segment between two positions
            (``z`` or ``t``): the step budget and the replay's static shape.
            Reverse-mode memory grows only as its square root, about
            :math:`(2\sqrt{\mathtt{max\_steps}}+2m)N` complex numbers plus a
            few tens of fields (measured with jax 0.12.1 on CPU), for :math:`m`
            snapshots on :math:`N` points.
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
    r"""The accepted steps of a run, as fractions of its segments.

    Slot :math:`k` of segment :math:`j` is a step of length
    :math:`h=s_{jk}(z_j-z_{j-1})` with :math:`z_{-1}=0`, where the positions (``z`` or
    ``t``) are those of :func:`propagate` and :func:`evolve`; zero entries are padding.
    A schedule can be passed back to :func:`propagate` or :func:`evolve` to replay it:
    tolerances are then ignored and the result is the exact discrete scheme on
    that schedule, which is what a gradient or a batch sharing one plan wants.

    Args:
        fractions: :math:`s_{jk}\in[0,1]`, shape ``(m, max_steps)``.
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
        envelope: :math:`A(z_j,T_n)` in :math:`\sqrt{\mathrm W}`, ``(m, N)`` complex128.
        grid: The grid it was computed on.
        schedule: The accepted steps (replayable).
        success: 0-d bool, ``False`` if the step budget ran out
            (``throw=False`` only; otherwise it raises).
        dispersion_band: :math:`(\omega_\min,\omega_\max)` in rad/s, the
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
        r""":math:`\tilde A(\Omega_k)`, natural FFT order.

        Its unit is :math:`\sqrt{\mathrm W}\,\mathrm{s}`.
        """
        return self.grid.to_spectrum(self.envelope)

    @property
    def power(self) -> Array:
        r""":math:`|A|^2` in W, ``(m, N)``."""
        return _squared_modulus(self.envelope)

    @property
    def energy(self) -> Array:
        r""":math:`\sum_n|A_n|^2\Delta t` in J, ``(m,)``."""
        return jnp.sum(self.power, axis=-1) * self.grid.dt

    @property
    def energy_spectral_density(self) -> Array:
        r""":math:`|\tilde A|^2` in J/Hz, ``(m, N)``."""
        return _squared_modulus(self.spectrum)

    @property
    def n_steps(self) -> Array:
        """Total number of accepted steps (0-d integer)."""
        return jnp.sum(self.schedule.accepted)

    @property
    def energy_outside_band(self) -> Array | None:
        r"""Fraction of the energy at :math:`\omega_k` outside the tabulated band.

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


def _propagate_planned(
    envelope: Array, waveguide: Waveguide, grid: Grid, zs: Array, options: SolverOptions
) -> PropagationResult:
    env, fractions, accepted, rejected, code, _ = run_planned(
        envelope, waveguide, grid, zs, options, build=_medium, axis=Z_AXIS
    )
    schedule = StepSchedule(
        fractions=fractions,
        accepted=accepted,
        rejected=rejected,
        method=options.method,
    )
    return PropagationResult(
        z=zs,
        envelope=env,
        grid=grid,
        schedule=schedule,
        success=code == _planner.OK,
        dispersion_band=_band_of(waveguide),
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
    env, success = run_replayed(
        envelope,
        waveguide,
        grid,
        zs,
        options=options,
        schedule=schedule,
        build=_medium,
        axis=Z_AXIS,
    )
    return PropagationResult(
        z=zs,
        envelope=env,
        grid=grid,
        schedule=schedule,
        success=success,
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

    Solves :math:`\partial_zA=\hat DA+\hat N(A)` in the frame moving at the group
    delay of the carrier, with the conventions of :mod:`kerrax.conventions`.

    Args:
        envelope: Input :math:`A(0,T_n)` in :math:`\sqrt{\mathrm W}`, shape ``(N,)``.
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
            schedule whose fractions of a segment do not lie in :math:`[0,1]` and sum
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
    zs = _checked_positions(z, Z_AXIS)
    if schedule is not None:
        _check_schedule(schedule, options, zs, Z_AXIS)
    if waveguide.raman is not None:
        check_raman_window(waveguide.raman, grid)
    if schedule is None:
        return _propagate_planned(env, waveguide, grid, zs, options)
    return _propagate_replayed(
        env, waveguide, grid, zs, options=options, schedule=schedule
    )
