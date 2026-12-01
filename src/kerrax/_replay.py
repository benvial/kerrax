r"""Replay of a step schedule: nested scans, block checkpoints, exact padding.

The schedule is an array of fractions :math:`s_{jk}\in[0,1]` of the segment lengths
:math:`\Delta z_j`, so that slot :math:`k` of segment :math:`j` is a step of length
:math:`h=s_{jk}\Delta z_j`. An outer ``scan`` runs over the segments and emits the
field at the end of each. Inside a segment the :math:`K` slots (``max_steps``) are
padded with fewer than :math:`B` zero slots and grouped into step blocks of
:math:`B=\lceil\sqrt K\rceil` slots; a middle ``scan`` runs over the blocks and an
inner one over the slots of a block. Slots with :math:`s_{jk}=0` are padding: they
are skipped by ``lax.cond`` because a step of length zero is an identity only to
round-off (the FFT round trip), whereas the skip is exact and also has an exact
zero gradient. A block whose slots are all padding is skipped whole. Each step
receives its absolute start (the segment start plus the lengths of the earlier
slots), which only a medium with a detuning scan uses.

Step, block and segment bodies are checkpointed, so reverse mode stores one field
per block plus one per slot of the block being recomputed, about
:math:`\lceil K/B\rceil+B\approx2\sqrt K` fields, and about two per segment;
:math:`B=\lceil\sqrt K\rceil` minimises :math:`\lceil K/B\rceil+B`. The steps run
in schedule order, so blocking changes no forward value; it only groups the
reverse-mode sums by block.

The differentiable inputs are the medium arrays, the initial spectrum and the
segment lengths; the fractions are data (the gradient is the exact derivative
of the discrete scheme on that schedule).
"""

import math

import jax
import jax.numpy as jnp
from jax import Array, lax

from kerrax._steppers import METHODS, Medium


def _block_shape(max_steps: int) -> tuple[int, int]:
    r"""Block count :math:`\lceil K/B\rceil`, size :math:`B=\lceil\sqrt K\rceil`."""
    b = math.isqrt(max_steps - 1) + 1
    return -(-max_steps // b), b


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

    n_blocks, block_size = _block_shape(fractions.shape[1])
    # zero fractions pad the row to whole blocks; padding slots are skipped exactly
    fractions = jnp.pad(
        fractions, ((0, 0), (0, n_blocks * block_size - fractions.shape[1]))
    )

    @jax.checkpoint
    def segment(spectrum, xs):
        row, dz, t_start = xs

        @jax.checkpoint
        def run_block(carry, slots):
            return lax.scan(slot, carry, (slots, jnp.full(slots.shape, dz)))[0]

        def block_body(carry, slots):
            # a block of padding only is an exact identity, so its slots never run
            return lax.cond(
                jnp.any(slots > 0), run_block, lambda c, _: c, carry, slots
            ), None

        (spectrum, _), _ = lax.scan(
            block_body, (spectrum, t_start), row.reshape(n_blocks, block_size)
        )
        return spectrum, spectrum

    starts = jnp.concatenate(
        [jnp.zeros(1, dtype=segment_lengths.dtype), jnp.cumsum(segment_lengths)[:-1]]
    )
    _, snapshots = lax.scan(segment, spectrum0, (fractions, segment_lengths, starts))
    return snapshots
