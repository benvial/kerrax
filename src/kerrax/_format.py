"""Physical text for the ``repr`` of kerrax's values (units, never raw SI floats)."""

import numpy as np
from jax.core import Tracer


def quantity(value, scale: float, unit: str) -> str:
    """``value * scale`` with its unit, or the placeholder for a traced value."""
    if isinstance(value, Tracer):
        return f"<traced> {unit}"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return f"array{tuple(np.shape(value))} {unit}"
    return f"{x * scale:.6g} {unit}"


def number(value) -> str:
    """A dimensionless value, or the placeholder for a traced one."""
    return quantity(value, 1.0, "").rstrip()
