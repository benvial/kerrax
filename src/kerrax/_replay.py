r"""Replay of a step schedule: nested scans with exact, cheap padding.

The schedule is an array of fractions :math:`s_{jk}\in[0,1]` of the segment lengths
:math:`\Delta z_j`, so that slot :math:`k` of segment :math:`j` is a step of length
:math:`h=s_{jk}\Delta z_j`. An outer ``scan`` runs over the segments and emits the
field at the end of each; an inner ``scan`` runs over the slots. Slots with
:math:`s_{jk}=0` are padding: they are skipped by ``lax.cond`` because a step of
length zero is an identity only to round-off (the FFT round trip), whereas
the skip is exact and also has an exact zero gradient. Each step receives its
absolute start (the segment start plus the lengths of the earlier slots), which
only a medium with a detuning scan uses. Both bodies are
checkpointed, so reverse mode stores one field per slot of one segment plus
one per segment, not one per accepted step.

The differentiable inputs are the medium arrays, the initial spectrum and the
segment lengths; the fractions are data (the gradient is the exact derivative
of the discrete scheme on that schedule).
"""

import jax
import jax.numpy as jnp
from jax import Array, lax

from kerrax._steppers import METHODS, Medium


def replay(
    spectrum0: Array,
    segment_lengths: Array,
    fractions: Array,
    medium: Medium,
    method: str,
) -> Array:
    r"""Snapshots after each segment.

    Args:
        spectrum0: Initial internal spectrum, ``(N,)`` complex.
        segment_lengths: :math:`\Delta z_j` in m, ``(m,)`` (a zero length is fine).
        fractions: :math:`s_{jk}`, ``(m, max_steps)``, zero-padded.
        medium: The right-hand side arrays.
        method: ``"rk4ip"`` or ``"split_step"``.

    Returns:
        Internal spectra at the segment ends, ``(m, N)``.
    """
    stepper = METHODS[method]

    @jax.checkpoint
    def step(spectrum, h, t):
        return stepper(spectrum, h, medium, t=t)

    def slot(carry, xs):
        spectrum, t = carry
        s, dz = xs
        out = lax.cond(s > 0, lambda a: step(a, s * dz, t), lambda a: a, spectrum)
        return (out, t + s * dz), None

    @jax.checkpoint
    def segment(spectrum, xs):
        row, dz, t_start = xs
        (spectrum, _), _ = lax.scan(
            slot, (spectrum, t_start), (row, jnp.full(row.shape, dz))
        )
        return spectrum, spectrum

    starts = jnp.concatenate(
        [jnp.zeros(1, dtype=segment_lengths.dtype), jnp.cumsum(segment_lengths)[:-1]]
    )
    _, snapshots = lax.scan(segment, spectrum0, (fractions, segment_lengths, starts))
    return snapshots
