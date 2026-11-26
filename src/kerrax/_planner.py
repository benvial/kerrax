r"""The adaptive step planner: accepted steps chosen under ``stop_gradient``.

For each segment between two snapshot positions the planner runs trial steps
of the chosen scheme with an I-controller on

$$\mathrm{err}=\frac{\lVert e\rVert_2}
{\mathrm{atol}+\mathrm{rtol}\,\lVert A_{n+1}\rVert_2}$$

(the discrete $\ell^2$ norm over the time grid, so that ``atol`` is in
$\sqrt{\mathrm W}$), accepts a step when $\mathrm{err}\le1$ and proposes
$h\leftarrow h\,\mathrm{clip}(0.9\,\mathrm{err}^{-1/(q+1)},0.2,5)$ with $q=3$
(RK4IP) or $q=2$ (split step), the order of the error estimate minus one. A
rejected step never grows. The first trial is the whole length, and a step
clipped to land on a snapshot position does not shrink the next proposal.

The result is the schedule (fractions of each segment), counts, the field at
every snapshot as the planner computed it, and a failure code: the planner
stops at the first segment that exhausts the budget of accepted steps (or of
rejected ones), reaches the step floor, meets a non-finite error estimate or
finds a decreasing position. Snapshots of that segment and of the later ones
stay NaN.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from kerrax._steppers import METHODS, Medium

OK, BUDGET, FLOOR, NON_FINITE, DECREASING = range(5)

_EPS = float(np.finfo(np.float64).eps)
_ORDER = {"rk4ip": 3.0, "split_step": 2.0}


class Plan(NamedTuple):
    """What the planner returns (all arrays)."""

    fractions: Array  # (m, max_steps)
    accepted: Array  # (m,)
    rejected: Array  # (m,)
    snapshots: Array  # (m, N) internal spectra, NaN from the failed segment on
    code: Array  # 0-d int: OK, BUDGET, FLOOR, NON_FINITE or DECREASING
    segment: Array  # 0-d int: the failing segment (m when none failed)


class _State(NamedTuple):
    seg: Array
    k: Array  # accepted steps so far in this segment
    spectrum: Array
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
    r"""Plan the accepted steps from $z=0$ through the positions ``zs``.

    Args:
        spectrum0: Initial internal spectrum, ``(N,)``.
        zs: Snapshot positions, ``(m,)``; the first segment starts at 0.
        medium: The right-hand side arrays.
        method: ``"rk4ip"`` or ``"split_step"``.
        rtol: Relative tolerance of the local error.
        atol: Absolute floor in $\sqrt{\mathrm W}$.
        max_steps: Slots (accepted steps) per segment; also the cap on the
            rejected steps per segment.
    """
    spectrum0, zs, medium, rtol, atol = lax.stop_gradient(
        (spectrum0, zs, medium, rtol, atol)
    )
    n_seg = zs.shape[0]
    n_points = spectrum0.shape[0]
    stepper = METHODS[method]
    expo = -1.0 / (_ORDER[method] + 1.0)
    to_time = jnp.sqrt(jnp.asarray(n_points, dtype=jnp.float64))  # Parseval
    zb = jnp.concatenate([jnp.zeros(1, dtype=zs.dtype), zs])
    # below this a step no longer moves z beyond round-off
    h_min = 64 * _EPS * jnp.maximum(zb[-1], 0.0)

    def norm(x):
        return to_time * jnp.sqrt(jnp.sum(jnp.abs(x) ** 2))

    def body(s: _State) -> _State:
        dz = zb[s.seg + 1] - zb[s.seg]
        zend = zb[s.seg + 1]
        decreasing = ~(dz >= 0)
        empty = (dz == 0) | decreasing
        rem = zend - s.z
        lands = empty | (s.h >= rem)
        ht = jnp.where(empty, 0.0, jnp.where(lands, rem, s.h))
        new, e = stepper(s.spectrum, ht, medium, with_error=True)
        ne = norm(e)
        err = jnp.where(ne == 0, 0.0, ne / (atol + rtol * norm(new)))
        finite = jnp.isfinite(err)
        err = jnp.where(finite, err, jnp.inf)
        acc = err <= 1.0
        fac = jnp.clip(0.9 * jnp.where(err > 0, err, 1e-10) ** expo, 0.2, 5.0)
        fac = jnp.where(acc, fac, jnp.minimum(fac, 0.9))
        h_next = jnp.where(empty, s.h, jnp.where(lands & acc, s.h * fac, ht * fac))
        step_done = acc & ~empty
        k_new = jnp.where(step_done, s.k + 1, s.k)
        accepted = s.accepted.at[s.seg].add(step_done)
        rejected = s.rejected.at[s.seg].add(~acc)
        code = jnp.select(
            [
                decreasing,
                ~acc & (h_next < h_min),
                (step_done & ~lands & (k_new >= max_steps))
                | (~acc & (rejected[s.seg] >= max_steps)),
            ],
            [DECREASING, jnp.where(finite, FLOOR, NON_FINITE), BUDGET],
            OK,
        )
        spectrum = jnp.where(step_done, new, s.spectrum)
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
        z=jnp.zeros((), dtype=zs.dtype),
        h=jnp.maximum(zb[-1], 0.0),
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
