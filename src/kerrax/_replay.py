r"""Replay of a step schedule: nested scans with exact, cheap padding.

The schedule is an array of fractions $s_{jk}\in[0,1]$ of the segment lengths
$\Delta z_j$, so that slot $k$ of segment $j$ is a step of length
$h=s_{jk}\Delta z_j$. An outer ``scan`` runs over the segments and emits the
field at the end of each; an inner ``scan`` runs over the slots. Slots with
$s_{jk}=0$ are padding: they are skipped by ``lax.cond`` because a step of
length zero is an identity only to round-off (the FFT round trip), whereas
the skip is exact and also has an exact zero gradient. Both bodies are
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
        segment_lengths: $\Delta z_j$ in m, ``(m,)`` (a zero length is fine).
        fractions: $s_{jk}$, ``(m, max_steps)``, zero-padded.
        medium: The right-hand side arrays.
        method: ``"rk4ip"`` or ``"split_step"``.

    Returns:
        Internal spectra at the segment ends, ``(m, N)``.
    """
    stepper = METHODS[method]

    @jax.checkpoint
    def step(spectrum, h):
        return stepper(spectrum, h, medium)

    def slot(spectrum, xs):
        s, dz = xs
        out = lax.cond(s > 0, lambda a: step(a, s * dz), lambda a: a, spectrum)
        return out, None

    @jax.checkpoint
    def segment(spectrum, xs):
        row, dz = xs
        spectrum, _ = lax.scan(slot, spectrum, (row, jnp.full(row.shape, dz)))
        return spectrum, spectrum

    _, snapshots = lax.scan(segment, spectrum0, (fractions, segment_lengths))
    return snapshots
