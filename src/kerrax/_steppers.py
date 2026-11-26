r"""One-step integrators of the GNLSE in the interaction picture.

All steppers act on the internal spectrum $\tilde A=\mathrm{ifft}(A)$ (natural
FFT order; see :mod:`kerrax._nonlinear`), where the linear propagator
$e^{\hat D h}$ is a pointwise product. The equation is
$\partial_z\tilde A=\hat D\tilde A+\hat N(\tilde A)$ and a step of length $h$
(a Python or traced scalar, possibly zero or negative) maps $\tilde A(z)$ to
$\tilde A(z+h)$.

Two schemes are provided.

* RK4IP, the fourth-order Runge-Kutta scheme in the interaction picture, with
  the embedded third-order estimate of the pair ERK4(3)-IP: one extra
  nonlinear evaluation $k_5=h\hat N(\tilde A_{n+1})$ and the weights
  $\hat b=(\tfrac16,\tfrac13,\tfrac13,\tfrac1{15},\tfrac1{10})$ give
  $e=\tilde A^{(4)}_{n+1}-\tilde A^{(3)}_{n+1}=(k_4-k_5)/10$.
* The symmetric split step $e^{\hat Dh/2}\,\mathcal N_h\,e^{\hat Dh/2}$ whose
  nonlinear substep $\mathcal N_h$ is one classical RK4 step of
  $\partial_z\tilde A=\hat N(\tilde A)$. Its error estimate is step doubling:
  the difference of two half steps and one full step. The accepted solution is
  the two half steps.
"""

from collections.abc import Callable
from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from kerrax._nonlinear import nonlinear_operator

# Embedded third-order weights of the five RK4IP stages (the stage k_5 is the
# first-same-as-last evaluation at the new point).
EMBEDDED_WEIGHTS = (1 / 6, 1 / 3, 1 / 3, 1 / 15, 1 / 10)


class Medium(NamedTuple):
    """The arrays that define the right-hand side on a grid (a pytree)."""

    linear: Array  # \hat D(\Omega_k), (N,) complex, 1/m
    gamma: Array  # complex 0-d, 1/(W m)
    fraction: Array | None  # Raman fraction f_R (0-d) or None
    raman_transfer: Array | None  # \tilde H_R(\Omega_k), (N,), or None
    tau_shock: Array  # 0-d, s
    offset_omega: Array  # \Omega_k, (N,), rad/s


def nonlinear(medium: Medium) -> Callable[[Array], Array]:
    r"""The map $\tilde A\mapsto\hat N(\tilde A)$ of a medium."""

    def apply(spectrum: Array) -> Array:
        return nonlinear_operator(
            spectrum,
            gamma=medium.gamma,
            fraction=medium.fraction,
            raman_transfer=medium.raman_transfer,
            tau_shock=medium.tau_shock,
            offset_omega=medium.offset_omega,
        )

    return apply


def rk4ip_step(
    spectrum: Array, h: Array, medium: Medium, *, with_error: bool = False
) -> Array | tuple[Array, Array]:
    r"""One RK4IP step, optionally with the embedded error estimate.

    Returns $\tilde A_{n+1}$, or $(\tilde A_{n+1},e)$ with
    $e=(k_4-k_5)/10$ when ``with_error``.
    """
    nl = nonlinear(medium)
    half = jnp.exp(medium.linear * (h / 2))
    ai = half * spectrum
    k1 = half * (h * nl(spectrum))
    k2 = h * nl(ai + k1 / 2)
    k3 = h * nl(ai + k2 / 2)
    k4 = h * nl(half * (ai + k3))
    new = half * (ai + k1 / 6 + k2 / 3 + k3 / 3) + k4 / 6
    if not with_error:
        return new
    k5 = h * nl(new)
    return new, (k4 - k5) / 10


def _split_step(spectrum: Array, h: Array, medium: Medium) -> Array:
    nl = nonlinear(medium)
    half = jnp.exp(medium.linear * (h / 2))
    a = half * spectrum
    k1 = nl(a)
    k2 = nl(a + h / 2 * k1)
    k3 = nl(a + h / 2 * k2)
    k4 = nl(a + h * k3)
    a = a + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return half * a


def split_step(
    spectrum: Array, h: Array, medium: Medium, *, with_error: bool = False
) -> Array | tuple[Array, Array]:
    r"""One symmetric split step as two half steps, optionally with step doubling.

    The returned solution is the fine one (two steps of $h/2$); the estimate is
    $e=\tilde A_\mathrm{fine}-\tilde A_\mathrm{coarse}$ with the coarse solution
    one step of $h$. The estimate scales as $h^3$.
    """
    fine = _split_step(_split_step(spectrum, h / 2, medium), h / 2, medium)
    if not with_error:
        return fine
    return fine, fine - _split_step(spectrum, h, medium)


METHODS = {"rk4ip": rk4ip_step, "split_step": split_step}
