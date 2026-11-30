"""Pulse envelopes on a grid."""

import math

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from kerrax._grid import Grid

# FWHM of $\mathrm{sech}^2(T/T_0)$ is
# $2\,\mathrm{arccosh}(\sqrt2)T_0=2\ln(1+\sqrt2)T_0$.
_SECH_FWHM = 2.0 * math.log(1.0 + math.sqrt(2.0))
# FWHM of $\exp(-T^2/T_0^2)$ is $2\sqrt{\ln2}\,T_0$.
_GAUSS_FWHM = 2.0 * math.sqrt(math.log(2.0))


def _duration(t0, fwhm, factor: float):
    if (t0 is None) == (fwhm is None):
        raise ValueError(
            "give exactly one of t0 (the 1/e-type width parameter) and fwhm "
            "(full width at half maximum of the power), in seconds."
        )
    if t0 is not None:
        return jnp.asarray(t0, dtype=jnp.float64)
    return jnp.asarray(fwhm, dtype=jnp.float64) / factor


def sech_pulse(
    grid: Grid,
    *,
    peak_power: ArrayLike,
    t0: ArrayLike | None = None,
    fwhm: ArrayLike | None = None,
    chirp: ArrayLike = 0.0,
    delay: ArrayLike = 0.0,
) -> Array:
    r"""A hyperbolic-secant pulse envelope on ``grid``, complex128 of shape ``(N,)``.

    .. math::

        A=\sqrt{P_0}\,\mathrm{sech}\!\Big(\frac{T-T_c}{T_0}\Big)\,
        e^{-iC(T-T_c)^2/(2T_0^2)},\qquad
        \mathrm{FWHM}=2\,\mathrm{arccosh}(\sqrt2)\,T_0 .

    The chirp :math:`C` is Agrawal's: the instantaneous frequency offset is
    :math:`CT/T_0^2`, so :math:`C>0` is an up-chirp. All floats are differentiable.

    Args:
        grid: The grid.
        peak_power: Peak power :math:`P_0` in W.
        t0: Width parameter :math:`T_0` in s (exactly one of ``t0`` and ``fwhm``).
        fwhm: Full width at half maximum of the power in s.
        chirp: Chirp :math:`C` (dimensionless).
        delay: Pulse centre :math:`T_c` in s; positive is later.

    Raises:
        ValueError: not exactly one of ``t0`` and ``fwhm``.
    """
    t0_ = _duration(t0, fwhm, _SECH_FWHM)
    x = jnp.asarray(grid.time) - jnp.asarray(delay, dtype=jnp.float64)
    amp = jnp.sqrt(jnp.asarray(peak_power, dtype=jnp.float64)) / jnp.cosh(x / t0_)
    phase = -jnp.asarray(chirp, dtype=jnp.float64) * x**2 / (2.0 * t0_**2)
    return (amp * jnp.exp(1j * phase)).astype(jnp.complex128)


def gaussian_pulse(
    grid: Grid,
    *,
    peak_power: ArrayLike,
    t0: ArrayLike | None = None,
    fwhm: ArrayLike | None = None,
    chirp: ArrayLike = 0.0,
    delay: ArrayLike = 0.0,
) -> Array:
    r"""A Gaussian pulse envelope on ``grid``, complex128 of shape ``(N,)``.

    .. math::

        A=\sqrt{P_0}\,e^{-(1+iC)(T-T_c)^2/(2T_0^2)},\qquad
        \mathrm{FWHM}=2\sqrt{\ln2}\,T_0 .

    The chirp :math:`C` is Agrawal's: the instantaneous frequency offset is
    :math:`CT/T_0^2`, so :math:`C>0` is an up-chirp. All floats are differentiable.

    Args:
        grid: The grid.
        peak_power: Peak power :math:`P_0` in W.
        t0: Width parameter :math:`T_0` in s (exactly one of ``t0`` and ``fwhm``).
        fwhm: Full width at half maximum of the power in s.
        chirp: Chirp :math:`C` (dimensionless).
        delay: Pulse centre :math:`T_c` in s; positive is later.

    Raises:
        ValueError: not exactly one of ``t0`` and ``fwhm``.
    """
    t0_ = _duration(t0, fwhm, _GAUSS_FWHM)
    x = jnp.asarray(grid.time) - jnp.asarray(delay, dtype=jnp.float64)
    c = jnp.asarray(chirp, dtype=jnp.float64)
    p0 = jnp.asarray(peak_power, dtype=jnp.float64)
    return (jnp.sqrt(p0) * jnp.exp(-(1.0 + 1j * c) * x**2 / (2.0 * t0_**2))).astype(
        jnp.complex128
    )
