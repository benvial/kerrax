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

# Weights of the five RK4IP stages $(k_1,\dots,k_5)$, the fifth being the
# first-same-as-last evaluation at the new point. In the interaction picture
# the fourth-order solution uses $b$ (only $k_1,\dots,k_4$, through the
# propagator factors of the step), the embedded third-order one uses
# $\hat b$, and the error estimate is $e=\sum_i(b_i-\hat b_i)k_i$, in which
# only $k_4$ and $k_5$ survive.
SOLUTION_WEIGHTS = (1 / 6, 1 / 3, 1 / 3, 1 / 6, 0.0)
EMBEDDED_WEIGHTS = (1 / 6, 1 / 3, 1 / 3, 1 / 15, 1 / 10)
_ERROR_K4, _ERROR_K5 = (SOLUTION_WEIGHTS[i] - EMBEDDED_WEIGHTS[i] for i in (3, 4))


class Medium(NamedTuple):
    """The arrays that define the right-hand side on a grid (a pytree)."""

    linear: Array  # $\hat D(\Omega_k)$, ``(N,)`` complex, 1/m
    gamma: Array  # complex 0-d, 1/(W m)
    fraction: Array | None  # Raman fraction $f_R$ (0-d) or ``None``
    raman_transfer: Array | None  # $\tilde H_R(\Omega_k)$, ``(N,)``, or ``None``
    tau_shock: Array  # 0-d, s
    offset_omega: Array  # $\Omega_k$, ``(N,)``, rad/s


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


def rk4ip_step_fsal(
    spectrum: Array, h: Array, medium: Medium, n0: Array | None = None
) -> tuple[Array, Array, Array]:
    r"""One RK4IP step with its error estimate and the evaluation at the new point.

    Args:
        spectrum: $\tilde A_n$.
        h: Step length in m.
        medium: The right-hand side arrays.
        n0: $\hat N(\tilde A_n)$ when it is known (the previous step's third
            return value), which saves one evaluation; computed when ``None``.

    Returns:
        $(\tilde A_{n+1},e,\hat N(\tilde A_{n+1}))$ with $e=\sum_i(b_i-\hat
        b_i)k_i=(k_4-k_5)/10$ and $k_5=h\hat N(\tilde A_{n+1})$.
    """
    nl = nonlinear(medium)
    half = jnp.exp(medium.linear * (h / 2))
    ai = half * spectrum
    k1 = half * (h * (nl(spectrum) if n0 is None else n0))
    k2 = h * nl(ai + k1 / 2)
    k3 = h * nl(ai + k2 / 2)
    k4 = h * nl(half * (ai + k3))
    new = half * (ai + k1 / 6 + k2 / 3 + k3 / 3) + k4 / 6
    n_new = nl(new)
    return new, _ERROR_K4 * k4 + _ERROR_K5 * (h * n_new), n_new


def rk4ip_step(
    spectrum: Array, h: Array, medium: Medium, *, with_error: bool = False
) -> Array | tuple[Array, Array]:
    r"""One RK4IP step, optionally with the embedded error estimate.

    Returns $\tilde A_{n+1}$, or $(\tilde A_{n+1},e)$ with
    $e=(k_4-k_5)/10$ when ``with_error``.
    """
    if with_error:
        new, e, _ = rk4ip_step_fsal(spectrum, h, medium)
        return new, e
    nl = nonlinear(medium)
    half = jnp.exp(medium.linear * (h / 2))
    ai = half * spectrum
    k1 = half * (h * nl(spectrum))
    k2 = h * nl(ai + k1 / 2)
    k3 = h * nl(ai + k2 / 2)
    k4 = h * nl(half * (ai + k3))
    return half * (ai + k1 / 6 + k2 / 3 + k3 / 3) + k4 / 6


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
