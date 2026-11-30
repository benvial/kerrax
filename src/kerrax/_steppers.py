r"""One-step integrators of the GNLSE in the interaction picture.

All steppers act on the internal spectrum :math:`\tilde A=\mathrm{ifft}(A)` (natural
FFT order; see :mod:`kerrax._nonlinear`), where the linear propagator
:math:`e^{\hat D h}` is a pointwise product. The equation is
:math:`\partial_z\tilde A=\hat D\tilde A+\hat N(\tilde A)` and a step of length
:math:`h` (a Python or traced scalar, possibly zero or negative) maps :math:`\tilde
A(z)` to :math:`\tilde A(z+h)`.

Two schemes are provided.

* RK4IP, the fourth-order Runge-Kutta scheme in the interaction picture, with
  the embedded third-order estimate of the pair ERK4(3)-IP: one extra
  nonlinear evaluation :math:`k_5=h\hat N(\tilde A_{n+1})` and the weights
  :math:`\hat b=(\tfrac16,\tfrac13,\tfrac13,\tfrac1{15},\tfrac1{10})` give
  :math:`e=\tilde A^{(4)}_{n+1}-\tilde A^{(3)}_{n+1}=(k_4-k_5)/10`. With a drive
  the estimate adds the quadrature error of the drive (see below).
* The symmetric split step :math:`e^{\hat Dh/2}\,\mathcal N_h\,e^{\hat Dh/2}` whose
  nonlinear substep :math:`\mathcal N_h` is one classical RK4 step of
  :math:`\partial_z\tilde A=\hat N(\tilde A)`. Its error estimate is step doubling:
  the difference of two half steps and one full step. The accepted solution is
  the two half steps.

Two optional additions serve resonators. A ``drive`` is a constant additive term
of the right-hand side (it enters every RK4 stage, never the linear flow). A
``scan`` is a piecewise-linear uniform detuning :math:`\Delta\omega(t)` whose flow over
:math:`[a,b]` is the scalar :math:`e^{-i[\Phi(b)-\Phi(a)]}` with
:math:`\Phi=\int_0^t\Delta\omega` in closed form; each step then takes its absolute
start :math:`t` and uses two different half-step propagators. Without both, the
operations are those of the autonomous scheme.

The drive is blind to the embedded RK4IP estimate: :math:`k_4` and :math:`k_5` both sit
at the end of the step, so a constant :math:`F` cancels from :math:`k_4-k_5`, and a
field whose :math:`\hat N` is negligible (a cold cavity, vacuum noise) would be stepped
across the whole horizon. In the end frame the RK4IP stages integrate
:math:`\int_0^hU(h,s)F\,\mathrm ds`, with :math:`U(h,s)` the linear flow (scan phase
included) from :math:`t+s` to :math:`t+h`, by Simpson's rule :math:`S_h` on the nodes
:math:`0,h/2,h`. The RK4IP estimate therefore adds :math:`e_F=h(S_h-B_h)F`, with
:math:`B_h` Boole's rule on the quarter nodes: :math:`S_h-B_h` is the Simpson error to
:math:`O(h^7)`, two more exponentials and two more scan phases per step, no extra
evaluation of :math:`\hat N`. The solution itself is unchanged.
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


class ScanKnots(NamedTuple):
    """Knots of a piecewise-linear uniform detuning (a pytree).

    Held constant outside the knots; a repeated time is a jump.
    """

    t: Array  # ``(k,)`` non-decreasing, evolution variable units
    omega: Array  # ``(k,)`` detuning, 1/(evolution variable units)


class Medium(NamedTuple):
    """The arrays that define the right-hand side on a grid (a pytree)."""

    linear: Array  # $\hat D(\Omega_k)$, ``(N,)`` complex, 1/m
    gamma: Array  # complex 0-d, 1/(W m)
    fraction: Array | None  # Raman fraction $f_R$ (0-d) or ``None``
    raman_transfer: Array | None  # $\tilde H_R(\Omega_k)$, ``(N,)``, or ``None``
    tau_shock: Array  # 0-d, s
    offset_omega: Array  # $\Omega_k$, ``(N,)``, rad/s
    drive: Array | None = None  # constant additive term, ``(N,)`` internal spectrum
    scan: ScanKnots | None = None  # detuning knots, integrated exactly


def _scan_pieces(knots: ScanKnots) -> tuple[Array, Array, Array, Array, Array]:
    """The pieces of the scan: ``dt``, then per piece start, phase, rate and curvature.

    Piece 0 is the stretch before the first knot, piece :math:`k+1` starts at knot
    :math:`k`; the last knot has no slope of its own. Where two knots share a time the
    slope is zero, so a jump keeps the phase continuous.
    """
    kt, kw = knots.t, knots.omega
    dt = jnp.diff(kt)
    cumulative = kt[0] * kw[0] + jnp.concatenate(
        [jnp.zeros(1, dtype=kt.dtype), jnp.cumsum(0.5 * (kw[:-1] + kw[1:]) * dt)]
    )
    slope = jnp.where(dt > 0, jnp.diff(kw) / jnp.where(dt > 0, dt, 1.0), 0.0)
    zero = jnp.zeros(1, dtype=kt.dtype)
    start = jnp.concatenate([kt[:1], kt])
    value = jnp.concatenate([cumulative[:1], cumulative])
    rate = jnp.concatenate([kw[:1], kw])
    curve = jnp.concatenate([zero, slope, zero])
    return dt, start, value, rate, curve


def scan_phase(knots: ScanKnots, t: Array) -> Array:
    r""":math:`\Phi(t)=\int_0^t\Delta\omega\,\mathrm dt'`.

    The detuning is piecewise linear.

    Cumulative trapezoids over the knots, a quadratic inside each interval, and
    the end values held constant outside (linear in :math:`t`). Where two knots share
    a time the slope is taken as zero, so a jump keeps :math:`\Phi` continuous; a
    decreasing pair gives NaN. Differentiable in :math:`t`, the knot times and the
    knot values.

    Args:
        knots: The detuning knots.
        t: Time, a 0-d array.
    """
    dt, start, value, rate, curve = _scan_pieces(knots)
    i = jnp.searchsorted(knots.t, t, side="right")
    tau = t - start[i]
    phase = value[i] + tau * (rate[i] + 0.5 * curve[i] * tau)
    # a decreasing pair of knots is not a scan: poison the whole phase
    return phase + jnp.where(jnp.any(dt < 0), jnp.nan, 0.0)


def scan_detuning(knots: ScanKnots, t: Array) -> Array:
    r""":math:`\Delta\omega(t)=\mathrm d\Phi/\mathrm dt` from the right, for any ``t``.

    At a repeated knot time (a jump) this is the value after the jump, the
    derivative of :func:`scan_phase` from the right.
    """
    _, start, _, rate, curve = _scan_pieces(knots)
    i = jnp.searchsorted(knots.t, t, side="right")
    return rate[i] + curve[i] * (t - start[i])


def nonlinear(medium: Medium) -> Callable[[Array], Array]:
    r"""The map :math:`\tilde A\mapsto\hat N(\tilde A)` (plus the drive) of a medium."""
    drive = medium.drive

    def base(spectrum: Array) -> Array:
        return nonlinear_operator(
            spectrum,
            gamma=medium.gamma,
            fraction=medium.fraction,
            raman_transfer=medium.raman_transfer,
            tau_shock=medium.tau_shock,
            offset_omega=medium.offset_omega,
        )

    if drive is None:
        return base

    def apply(spectrum: Array) -> Array:
        return base(spectrum) + drive

    return apply


def _half_propagators(medium: Medium, h: Array, t: Array | None) -> tuple[Array, Array]:
    r"""The propagators of the two halves of a step from :math:`t` to :math:`t+h`.

    Equal without a scan (the autonomous :math:`e^{\texttt{linear}\,h/2}`); with one,
    each half carries its own exact detuning phase.
    """
    half = jnp.exp(medium.linear * (h / 2))
    if medium.scan is None:
        return half, half
    if t is None:
        msg = "a medium with a detuning scan needs the absolute step start t."
        raise ValueError(msg)
    phi = [scan_phase(medium.scan, t + f * h) for f in (0.0, 0.5, 1.0)]
    first = jnp.exp(medium.linear * (h / 2) - 1j * (phi[1] - phi[0]))
    second = jnp.exp(medium.linear * (h / 2) - 1j * (phi[2] - phi[1]))
    return first, second


def _flow(medium: Medium, h: Array, t: Array | None, start: float) -> Array:
    r""":math:`U(h,s)`, the linear flow from :math:`t+s` to :math:`t+h`.

    Here :math:`s=\texttt{start}\,h`.
    """
    length = (1.0 - start) * h
    # a scan without t has already been refused by the half-step propagators
    if medium.scan is None or t is None:
        return jnp.exp(medium.linear * length)
    phase = scan_phase(medium.scan, t + h) - scan_phase(medium.scan, t + start * h)
    return jnp.exp(medium.linear * length - 1j * phase)


def _drive_error(  # noqa: PLR0917 (the step's own quantities)
    medium: Medium, drive: Array, h: Array, t: Array | None, half: Array, half2: Array
) -> Array:
    r""":math:`e_F=h(S_h-B_h)F`: Simpson minus Boole.

    The integral is :math:`\int_0^hU(h,s)F\,\mathrm{d}s`.

    The RK4IP stages give the drive the Simpson weights
    :math:`(U(h,0)+4U(h,h/2)+1)/6` (with :math:`U(h,0)` the product of the two half-step
    propagators), Boole's rule the weights :math:`(7,32,12,32,7)/90` on the quarter
    nodes.
    """
    full, mid = half2 * half, half2
    quarter, three_quarters = _flow(medium, h, t, 0.25), _flow(medium, h, t, 0.75)
    simpson = (full + 4 * mid + 1) / 6
    boole = (7 * full + 32 * quarter + 12 * mid + 32 * three_quarters + 7) / 90
    return h * (simpson - boole) * drive


def rk4ip_step_fsal(
    spectrum: Array,
    h: Array,
    medium: Medium,
    n0: Array | None = None,
    t: Array | None = None,
) -> tuple[Array, Array, Array]:
    r"""One RK4IP step with its error estimate and the evaluation at the new point.

    Args:
        spectrum: :math:`\tilde A_n`.
        h: Step length in m.
        medium: The right-hand side arrays.
        n0: :math:`\hat N(\tilde A_n)` when it is known (the previous step's third
            return value), which saves one evaluation; computed when ``None``.
        t: Absolute start of the step; needed only with a detuning scan.

    Returns:
        :math:`(\tilde A_{n+1},e,\hat N(\tilde A_{n+1}))` with :math:`e=\sum_i(b_i-\hat
        b_i)k_i=(k_4-k_5)/10` and :math:`k_5=h\hat N(\tilde A_{n+1})`, plus the
        drive quadrature error :math:`e_F` when the medium has a drive.
    """
    nl = nonlinear(medium)
    half, half2 = _half_propagators(medium, h, t)
    ai = half * spectrum
    k1 = half * (h * (nl(spectrum) if n0 is None else n0))
    k2 = h * nl(ai + k1 / 2)
    k3 = h * nl(ai + k2 / 2)
    k4 = h * nl(half2 * (ai + k3))
    new = half2 * (ai + k1 / 6 + k2 / 3 + k3 / 3) + k4 / 6
    n_new = nl(new)
    error = _ERROR_K4 * k4 + _ERROR_K5 * (h * n_new)
    if medium.drive is not None:
        error = error + _drive_error(medium, medium.drive, h, t, half, half2)
    return new, error, n_new


def rk4ip_step(
    spectrum: Array,
    h: Array,
    medium: Medium,
    *,
    with_error: bool = False,
    t: Array | None = None,
) -> Array | tuple[Array, Array]:
    r"""One RK4IP step, optionally with the embedded error estimate.

    ``t`` is the absolute start of the step, needed only with a detuning scan.

    Returns :math:`\tilde A_{n+1}`, or :math:`(\tilde A_{n+1},e)` with
    :math:`e=(k_4-k_5)/10` (plus :math:`e_F` with a drive) when ``with_error``.
    """
    if with_error:
        new, e, _ = rk4ip_step_fsal(spectrum, h, medium, t=t)
        return new, e
    nl = nonlinear(medium)
    half, half2 = _half_propagators(medium, h, t)
    ai = half * spectrum
    k1 = half * (h * nl(spectrum))
    k2 = h * nl(ai + k1 / 2)
    k3 = h * nl(ai + k2 / 2)
    k4 = h * nl(half2 * (ai + k3))
    return half2 * (ai + k1 / 6 + k2 / 3 + k3 / 3) + k4 / 6


def _split_step(
    spectrum: Array, h: Array, medium: Medium, t: Array | None = None
) -> Array:
    nl = nonlinear(medium)
    half, half2 = _half_propagators(medium, h, t)
    a = half * spectrum
    k1 = nl(a)
    k2 = nl(a + h / 2 * k1)
    k3 = nl(a + h / 2 * k2)
    k4 = nl(a + h * k3)
    a = a + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return half2 * a


def split_step(
    spectrum: Array,
    h: Array,
    medium: Medium,
    *,
    with_error: bool = False,
    t: Array | None = None,
) -> Array | tuple[Array, Array]:
    r"""One symmetric split step as two half steps, optionally with step doubling.

    The returned solution is the fine one (two steps of :math:`h/2`); the estimate is
    :math:`e=\tilde A_\mathrm{fine}-\tilde A_\mathrm{coarse}` with the coarse solution
    one step of :math:`h`. The estimate scales as :math:`h^3`. ``t`` is the absolute
    start of the step, needed only with a detuning scan.
    """
    t_mid = None if t is None else t + h / 2
    fine = _split_step(_split_step(spectrum, h / 2, medium, t), h / 2, medium, t_mid)
    if not with_error:
        return fine
    return fine, fine - _split_step(spectrum, h, medium, t)


METHODS = {"rk4ip": rk4ip_step, "split_step": split_step}
