"""Characteristic lengths and soliton helpers (scalars, SI, differentiable)."""

import jax.numpy as jnp
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike


def _f(x) -> Array:
    return jnp.asarray(x, dtype=jnp.float64)


def _re(x) -> Array:
    return jnp.real(jnp.asarray(x))


def dispersion_length(*, beta2: ArrayLike, t0: ArrayLike) -> Array:
    r"""Dispersion length :math:`L_D=T_0^2/|\beta_2|` in m."""
    return _f(t0) ** 2 / jnp.abs(_f(beta2))


def nonlinear_length(*, gamma: ArrayLike, peak_power: ArrayLike) -> Array:
    r"""Nonlinear length :math:`L_\mathrm{NL}=1/(\mathrm{Re}\,\gamma\,P_0)` in m."""
    return 1.0 / (_re(gamma) * _f(peak_power))


def soliton_order(
    *, beta2: ArrayLike, gamma: ArrayLike, peak_power: ArrayLike, t0: ArrayLike
) -> Array:
    r"""Soliton order :math:`N=\sqrt{L_D/L_\mathrm{NL}}`."""
    ld = dispersion_length(beta2=beta2, t0=t0)
    lnl = nonlinear_length(gamma=gamma, peak_power=peak_power)
    return jnp.sqrt(ld / lnl)


def soliton_peak_power(
    *, beta2: ArrayLike, gamma: ArrayLike, t0: ArrayLike, order: ArrayLike = 1
) -> Array:
    r"""Peak power in W of a soliton of order :math:`N`.

    :math:`P_0=N^2|\beta_2|/(\mathrm{Re}\,\gamma\,T_0^2)`.

    Raises:
        ValueError: :math:`\beta_2\ge0` (checked when concrete): bright solitons need
            anomalous dispersion.
    """
    b2 = _f(beta2)
    if not isinstance(b2, Tracer) and bool(jnp.any(b2 >= 0)):
        raise ValueError(
            "bright solitons need anomalous dispersion, beta2 < 0 (s^2/m); got "
            f"beta2 = {beta2!r}. For normal dispersion no soliton exists."
        )
    return _f(order) ** 2 * jnp.abs(b2) / (_re(gamma) * _f(t0) ** 2)


def soliton_period(*, beta2: ArrayLike, t0: ArrayLike) -> Array:
    r"""Soliton period :math:`z_0=\frac{\pi}{2}L_D` in m."""
    return 0.5 * jnp.pi * dispersion_length(beta2=beta2, t0=t0)
