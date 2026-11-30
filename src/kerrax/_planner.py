r"""The adaptive step planner: accepted steps chosen under ``stop_gradient``.

The evolution variable is a position :math:`z` (m) or a time :math:`t` (s); the planner
treats it as one number and hands each step its absolute start.

For each segment between two snapshot positions the planner runs trial steps
of the chosen scheme with an I-controller on

.. math::

    \mathrm{err}=\frac{\lVert e\rVert_2}
    {\mathrm{atol}+\mathrm{rtol}\,\lVert A_{n+1}\rVert_2}

(the discrete :math:`\ell^2` norm over the time grid, so that ``atol`` is in
:math:`\sqrt{\mathrm W}`), accepts a step when :math:`\mathrm{err}\le1` and proposes
:math:`h\leftarrow h\,\mathrm{clip}(0.9\,\mathrm{err}^{-1/(q+1)},0.2,5)` with
:math:`q=3` (RK4IP) or :math:`q=2` (split step), the order of the error estimate minus
one. A rejected step never grows. The first trial is the whole length. A step clipped
to land on a snapshot position tried less than the proposal, so the next proposal
is the larger of the old one and the clipped step's own growth: it neither
shrinks nor grows from an error measured on a shorter step. RK4IP carries the
nonlinear term at the new point into the next trial (first same as last), so an
accepted step costs four evaluations of :math:`\hat N`, not five.

The result is the schedule (fractions of each segment), counts, the field at
every snapshot as the planner computed it, and a failure code: the planner
stops at the first segment that exhausts the budget of accepted steps (or of
rejected ones), reaches the step floor, meets a non-finite error estimate,
finds a decreasing position or a position that is negative or not finite.
Snapshots of that segment and of the later ones stay NaN.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from kerrax._steppers import METHODS, Medium, nonlinear, rk4ip_step_fsal

OK, BUDGET, FLOOR, NON_FINITE, DECREASING, INVALID_Z = range(6)

_EPS = float(np.finfo(np.float64).eps)
_ORDER = {"rk4ip": 3.0, "split_step": 2.0}


class Plan(NamedTuple):
    """What the planner returns (all arrays)."""

    fractions: Array  # (m, max_steps)
    accepted: Array  # (m,)
    rejected: Array  # (m,)
    snapshots: Array  # (m, N) internal spectra, NaN from the failed segment on
    code: Array  # 0-d int: OK, BUDGET, FLOOR, NON_FINITE, DECREASING or INVALID_Z
    segment: Array  # 0-d int: the failing segment (m when none failed)


class _State(NamedTuple):
    seg: Array
    k: Array  # accepted steps so far in this segment
    spectrum: Array
    nl: Array  # \hat N(spectrum) for RK4IP (first same as last), else unused
    z: Array
    h: Array  # proposed next step
    fractions: Array
    snapshots: Array
    accepted: Array
    rejected: Array
    code: Array


def plan(
    spectrum0: Array,
    zs: Array,
    medium: Medium,
    method: str,
    *,
    rtol: Array,
    atol: Array,
    max_steps: int,
) -> Plan:
    r"""Plan the accepted steps from :math:`z=0` through the positions ``zs``.

    Args:
        spectrum0: Initial internal spectrum, ``(N,)``.
        zs: Snapshot positions, ``(m,)``; the first segment starts at 0.
        medium: The right-hand side arrays.
        method: ``"rk4ip"`` or ``"split_step"``.
        rtol: Relative tolerance of the local error.
        atol: Absolute floor in :math:`\sqrt{\mathrm W}`.
        max_steps: Slots (accepted steps) per segment; also the cap on the
            rejected steps per segment.
    """
    spectrum0, zs, medium, rtol, atol = lax.stop_gradient(
        (spectrum0, zs, medium, rtol, atol)
    )
    n_seg = zs.shape[0]
    n_points = spectrum0.shape[0]
    stepper = METHODS[method]
    fsal = method == "rk4ip"
    expo = -1.0 / (_ORDER[method] + 1.0)
    to_time = jnp.sqrt(jnp.asarray(n_points, dtype=jnp.float64))  # Parseval
    zb = jnp.concatenate([jnp.zeros(1, dtype=zs.dtype), zs])
    # below this a step no longer moves z beyond round-off
    z_ok = jnp.where(jnp.isfinite(zb), zb, 0.0)  # a bad position fails on its own
    z_max = jnp.maximum(jnp.max(z_ok), 0.0)
    h_min = 64 * _EPS * z_max

    def norm(x):
        return to_time * jnp.sqrt(jnp.sum(jnp.abs(x) ** 2))

    def body(s: _State) -> _State:
        dz = zb[s.seg + 1] - zb[s.seg]
        zend = zb[s.seg + 1]
        # a position that is NaN, infinite or negative is its own failure; a
        # finite one below the previous position is a decrease
        invalid = ~jnp.isfinite(zend) | (zend < 0)
        decreasing = ~invalid & (dz < 0)
        empty = (dz == 0) | decreasing | invalid
        rem = zend - s.z
        lands = empty | (s.h >= rem)
        ht = jnp.where(empty, 0.0, jnp.where(lands, rem, s.h))
        if fsal:
            new, e, nl_new = rk4ip_step_fsal(s.spectrum, ht, medium, s.nl, s.z)
        else:
            new, e = stepper(s.spectrum, ht, medium, with_error=True, t=s.z)
            nl_new = s.nl
        ne = norm(e)
        err = jnp.where(ne == 0, 0.0, ne / (atol + rtol * norm(new)))
        finite = jnp.isfinite(err)
        err = jnp.where(finite, err, jnp.inf)
        # an empty segment takes no step and cannot fail; a non-finite error
        # from a non-finite input cannot be cured by a smaller step
        acc = empty | (err <= 1.0)
        poisoned = ~finite & ~empty & ~jnp.isfinite(norm(s.spectrum))
        fac = jnp.clip(0.9 * jnp.where(err > 0, err, 1e-10) ** expo, 0.2, 5.0)
        fac = jnp.where(acc, fac, jnp.minimum(fac, 0.9))
        h_next = jnp.where(
            empty, s.h, jnp.where(lands & acc, jnp.maximum(s.h, ht * fac), ht * fac)
        )
        step_done = acc & ~empty
        k_new = jnp.where(step_done, s.k + 1, s.k)
        accepted = s.accepted.at[s.seg].add(step_done)
        rejected = s.rejected.at[s.seg].add(~acc)
        code = jnp.select(
            [
                invalid,
                decreasing,
                poisoned,
                ~acc & (h_next < h_min),
                ~acc & (rejected[s.seg] >= max_steps),
                step_done & ~lands & (k_new >= max_steps),
            ],
            [
                INVALID_Z,
                DECREASING,
                NON_FINITE,
                jnp.where(finite, FLOOR, NON_FINITE),
                jnp.where(finite, BUDGET, NON_FINITE),
                BUDGET,
            ],
            OK,
        )
        spectrum = jnp.where(step_done, new, s.spectrum)
        nl_carry = jnp.where(step_done, nl_new, s.nl)
        slot = jnp.minimum(s.k, max_steps - 1)
        frac = jnp.where(step_done, ht / jnp.where(empty, 1.0, dz), 0.0)
        fractions = s.fractions.at[s.seg, slot].add(frac)
        landed = acc & lands & (code == OK)
        snapshots = s.snapshots.at[s.seg].set(
            jnp.where(landed, spectrum, s.snapshots[s.seg])
        )
        return _State(
            seg=jnp.where(landed, s.seg + 1, s.seg),
            k=jnp.where(landed, 0, k_new),
            spectrum=spectrum,
            nl=nl_carry,
            z=jnp.where(acc, jnp.where(lands, zend, s.z + ht), s.z),
            h=h_next,
            fractions=fractions,
            snapshots=snapshots,
            accepted=accepted,
            rejected=rejected,
            code=code,
        )

    init = _State(
        seg=jnp.asarray(0),
        k=jnp.asarray(0),
        spectrum=spectrum0,
        nl=nonlinear(medium)(spectrum0) if fsal else jnp.zeros_like(spectrum0),
        z=jnp.zeros((), dtype=zs.dtype),
        h=z_max,
        fractions=jnp.zeros((n_seg, max_steps), dtype=zs.dtype),
        snapshots=jnp.full((n_seg, n_points), jnp.nan + 1j * jnp.nan),
        accepted=jnp.zeros(n_seg, dtype=jnp.int64),
        rejected=jnp.zeros(n_seg, dtype=jnp.int64),
        code=jnp.asarray(OK),
    )
    final = lax.while_loop(lambda s: (s.seg < n_seg) & (s.code == OK), body, init)
    return Plan(
        fractions=final.fractions,
        accepted=final.accepted,
        rejected=final.rejected,
        snapshots=final.snapshots,
        code=final.code,
        segment=final.seg,
    )
