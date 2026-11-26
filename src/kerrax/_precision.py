"""The double-precision guard."""

import jax


def _check_x64() -> None:
    """Raise if JAX is not running in double precision.

    Importing kerrax enables ``jax_enable_x64``; a user who switched it off
    afterwards would silently get single-precision spectra and underflowing SI
    coefficients, so the entry points call this and refuse instead.

    Raises:
        RuntimeError: ``jax_enable_x64`` is off.
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "kerrax runs in double precision, but jax_enable_x64 is off: single "
            "precision puts the spectral floor near -130 dB and underflows SI "
            "dispersion coefficients. Call "
            "jax.config.update('jax_enable_x64', True) before using kerrax."
        )
