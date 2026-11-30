"""Slow-time evolution of the intracavity field of a resonator (the LLE)."""

import dataclasses
from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from kerrax import _planner
from kerrax._grid import Grid
from kerrax._observables import LineObservables
from kerrax._precision import _check_x64
from kerrax._propagate import SolverOptions, StepSchedule, _band_of, _medium
from kerrax._pytree import register_fields
from kerrax._resonator import (
    DetuningScan,
    Pump,
    Resonator,
    _check_resonator_grid,
    _round_trip_time,
)
from kerrax._steppers import Medium, ScanKnots, scan_detuning
from kerrax._stepping import (
    T_AXIS,
    _check_schedule,
    _checked_positions,
    run_planned,
    run_replayed,
)


def _lle_medium(params: tuple[Resonator, Pump], grid: Grid) -> Medium:
    r"""The LLE as a medium in 1/s: the round-trip equation divided by :math:`t_R`.

    :math:`\partial_t\tilde E=\texttt{linear}\,\tilde E+\hat N(\tilde E)+\texttt{drive}`
    with :math:`\texttt{linear}=(L\hat D-\theta/2)/t_R-i(\omega_0-\omega_p)+
    i(1-T_w/t_R)\Omega`, :math:`\gamma\to\gamma L/t_R` and
    :math:`\texttt{drive}=\sqrt{\theta P}/t_R` on mode 0. A scalar detuning is folded
    into ``linear``; a scan travels as knots and is integrated exactly.
    """
    resonator, pump = params
    base = _medium(resonator.waveguide, grid)
    tr = _round_trip_time(resonator, grid.omega0)
    linear = (resonator.length * base.linear - resonator.coupling / 2) / tr + 1j * (
        1.0 - grid.time_window / tr
    ) * base.offset_omega
    scan = None
    if isinstance(pump.detuning, DetuningScan):
        scan = ScanKnots(t=pump.detuning.t, omega=pump.detuning.detuning)
    else:
        linear = linear - 1j * pump.detuning
    drive = (
        jnp.zeros(grid.n_points, dtype=jnp.complex128)
        .at[0]
        .set(jnp.sqrt(resonator.coupling * pump.power) / tr)
    )
    return base._replace(
        linear=linear,
        gamma=base.gamma * (resonator.length / tr),
        drive=drive,
        scan=scan,
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class EvolutionResult(LineObservables):
    r"""Snapshots of the intracavity field in slow time.

    Attributes:
        t: Snapshot times in s, ``(m,)``.
        field: :math:`E(t_j,T_n)` in :math:`\sqrt{\mathrm W}`, ``(m, N)`` complex128.
        grid: The grid it was computed on.
        resonator: The resonator.
        pump: The pump.
        schedule: The accepted steps (replayable).
        success: 0-d bool, ``False`` if the step budget ran out
            (``throw=False`` only; otherwise it raises).
        dispersion_band: :math:`(\omega_\min,\omega_\max)` in rad/s, the intersection
            of the bands of the tabulated dispersion and loss, or ``None``
            when neither is tabulated.

    The line observables ``mode_index``, ``mode_power``, ``intracavity_power``,
    ``through_port``, ``transmission`` and ``comb_power`` carry the snapshot
    axis first, ``(m,)`` or ``(m, N)``.
    """

    t: Array
    field: Array
    grid: Grid
    resonator: Resonator
    pump: Pump
    schedule: StepSchedule
    success: Array
    dispersion_band: tuple[float, float] | None = None

    def replace(self, **changes) -> "EvolutionResult":
        """A copy with some fields changed."""
        return dataclasses.replace(self, **changes)

    def __repr__(self) -> str:
        t = self.t
        span = (
            "<traced>"
            if isinstance(t, Tracer)
            else f"{float(t[0]):.6g} to {float(t[-1]):.6g}"
        )
        flag = "<traced>" if isinstance(self.success, Tracer) else bool(self.success)
        return (
            f"EvolutionResult(t={span} s ({t.shape[0]} snapshots), "
            f"field=shape {tuple(self.field.shape)} in sqrt(W), "
            f"schedule={self.schedule.fractions.shape[1]} slots per segment, "
            f"success={flag}, grid={self.grid!r})"
        )

    @property
    def n_steps(self) -> Array:
        """Total number of accepted steps (0-d integer)."""
        return jnp.sum(self.schedule.accepted)

    @property
    def detuning(self) -> Array:
        r"""The detuning :math:`\omega_0-\omega_p` in rad/s at each snapshot, ``(m,)``.

        At a jump of a scan (a repeated knot time) a snapshot on the knot reports
        the value after the jump, the one the run integrates from there.
        """
        det = self.pump.detuning
        if isinstance(det, DetuningScan):
            return scan_detuning(ScanKnots(det.t, det.detuning), self.t)
        return jnp.broadcast_to(det, self.t.shape)

    @property
    def energy_outside_band(self) -> Array | None:
        r"""Fraction of the intracavity power outside the table band.

        The power is at :math:`\omega_\mu`. ``(m,)``, or ``None`` without a table. A
        table is continued by its edge slope outside its band, so this is the validity
        signal of a run.
        """
        if self.dispersion_band is None:
            return None
        lo, hi = self.dispersion_band
        om = self.grid.omega
        outside = jnp.asarray((om < lo) | (om > hi))
        power = self.mode_power
        return jnp.sum(jnp.where(outside, power, 0.0), axis=-1) / jnp.sum(
            power, axis=-1
        )


register_fields(
    EvolutionResult, ("t", "field", "resonator", "pump", "schedule", "success")
)


def evolve(
    field: ArrayLike,
    resonator: Resonator,
    grid: Grid,
    *,
    pump: Pump,
    t: ArrayLike,
    options: SolverOptions | None = None,
    schedule: StepSchedule | None = None,
) -> EvolutionResult:
    r"""Evolve the intracavity field of a resonator in slow time.

    Solves the round-trip mean-field Lugiato-Lefever equation of
    :mod:`kerrax.conventions`,

    .. math::

        t_R\partial_t\tilde E_\mu=\Big[-\tfrac\theta2-i\delta_0+L\hat D(\Omega_\mu)
        +i(t_R-T_w)\Omega_\mu\Big]\tilde E_\mu+L\hat N_\mu(\tilde E)
        +\sqrt{\theta P}\,\delta_{\mu0},

    with the same adaptive or replayed steps as :func:`propagate`. A scalar
    detuning is constant; a :class:`~kerrax.DetuningScan` varies piecewise
    linearly and its phase is integrated exactly inside each step. Knots never
    split segments: a knot inside a step costs one order, so the scheme is of
    order three across it (order four elsewhere) and the adaptive control
    resolves that step. A jump inside a step is of order two.

    **Step budget.** ``options.max_steps`` bounds the accepted steps of one
    segment between two values of ``t``. Keep the segment length in photon
    lifetimes times the steps per lifetime below it. At ``rtol=1e-6`` a flat
    state takes 10 to 25 steps per lifetime, a soliton about :math:`14.5\zeta_0`, and
    spatiotemporal chaos up to 140. Under ``vmap`` every batch member runs the
    slowest member's steps: size ``max_steps`` two to four times the expected
    count. Resolve a scan trace by passing dense ``t``; each snapshot clips at
    most one step.

    The error control sees the pump as well as the Kerr term, so a cold cavity
    (:math:`\gamma=0`) or a weak field far below threshold is stepped to the
    tolerance too. There the global error goes as :math:`\mathrm{rtol}^{4/5}`, about
    :math:`0.15\,\mathrm{rtol}^{4/5}` over ten lifetimes.

    **Gradients.** Differentiation replays the frozen schedule and is exact for
    the discrete trajectory. Through chaotic dynamics it grows as
    :math:`e^{0.42\kappa t}` and carries no design information beyond about ten
    lifetimes: use :func:`steady_state`, which differentiates implicitly, for
    the gradient of a steady comb. The initial field is data (a noise seed has
    no gradient).

    **Model limit.** The pump-offset drift (the pump is not at the resonance, so
    a localised state would drift against the pump phase) is absent from the
    equation, here and in :func:`steady_state`; it moves a soliton by a fraction
    of the window over :math:`10^4` lifetimes at the largest detunings and leaves
    comb powers unchanged. There is no initial time: ``t=0`` is the input field
    and scan knots share that origin; to chain runs shift the knots.

    Args:
        field: The intracavity field :math:`E(0,T_n)` in :math:`\sqrt{\mathrm W}`,
            ``(N,)``.
        resonator: The resonator.
        grid: Its grid; build it with ``resonator.grid(n_modes)``.
        pump: The pump (power and scalar or scanned detuning).
        t: Snapshot times in s, a scalar or a non-decreasing 1-D array of
            finite non-negative values; the last is the end time. A leading 0
            returns the input.
        options: Numerical options (default :class:`SolverOptions`).
        schedule: The steps to take, shaped ``(len(t), options.max_steps)`` and
            of the same method; tolerances are then ignored.

    Returns:
        The :class:`EvolutionResult`.

    Raises:
        RuntimeError: double precision was switched off after import.
        ValueError: a field of the wrong shape, bad ``t``, a grid window that
            differs from the round-trip time by :math:`1/N` or more, a table
            dispersion that does not cover the grid, a schedule whose method or
            shape does not match, or (concrete) a schedule that does not
            cover its segments, such as the truncated schedule of a failed run.
        PropagationError: the planner failed (``throw=True``): step budget
            exhausted, step floor reached, non-finite error estimate (a scan
            with decreasing traced knots included), or a traced ``t`` that
            decreases or is negative or not finite. Under ``jit``, ``grad`` or
            ``vmap`` it is raised from a callback and JAX re-raises it as a
            ``JaxRuntimeError`` carrying the message.
    """
    _check_x64()
    options = SolverOptions() if options is None else options
    envelope = jnp.asarray(field, dtype=jnp.complex128)
    _check_resonator_grid(resonator, grid, envelope)
    ts = _checked_positions(t, T_AXIS)
    if schedule is not None:
        _check_schedule(schedule, options, ts, T_AXIS)
    params = (resonator, pump)
    if schedule is None:
        fields, fractions, accepted, rejected, code, _ = run_planned(
            envelope, params, grid, ts, options, build=_lle_medium, axis=T_AXIS
        )
        used = StepSchedule(
            fractions=fractions,
            accepted=accepted,
            rejected=rejected,
            method=options.method,
        )
        success = code == _planner.OK
    else:
        fields, success = run_replayed(
            envelope,
            params,
            grid,
            ts,
            options=options,
            schedule=schedule,
            build=_lle_medium,
            axis=T_AXIS,
        )
        used = schedule
    return EvolutionResult(
        t=ts,
        field=fields,
        grid=grid,
        resonator=resonator,
        pump=pump,
        schedule=used,
        success=success,
        dispersion_band=_band_of(resonator.waveguide),
    )
