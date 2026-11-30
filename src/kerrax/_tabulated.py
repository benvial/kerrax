"""A function of angular frequency known on samples: not-a-knot cubic spline."""

import dataclasses
import math
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp
import numpy as np
from jax import Array, lax
from jax.core import Tracer
from jax.typing import ArrayLike

from kerrax._format import quantity
from kerrax._grid import _C
from kerrax._pytree import register_fields

_MIN_ROWS = 4


def _knot_system(x: np.ndarray):
    r"""Static tridiagonal matrix of the second derivatives at interior knots.

    With the not-a-knot ends the second derivatives at the two end knots are
    linear in their neighbours (:math:`m_0` from :math:`m_1,m_2` and :math:`m_{M-1}`
    from :math:`m_{M-2},m_{M-3}`, continuity of the third derivative), so eliminating
    them leaves a tridiagonal system of size :math:`M-2` in :math:`m_1,\dots,m_{M-2}`.
    """
    h = np.diff(x)
    lower = h[:-1].copy()  # row $i$ couples $m_{i-1}$ with $h_{i-1}$
    diag = 2.0 * (h[:-1] + h[1:])
    upper = h[1:].copy()
    # row 1: $h_0m_0=h_0(1+h_0/h_1)m_1-(h_0^2/h_1)m_2$
    diag[0] += h[0] * (1.0 + h[0] / h[1])
    upper[0] -= h[0] ** 2 / h[1]
    # row $M-2$: $h_{M-2}m_{M-1}=g(1+g/f)m_{M-2}-(g^2/f)m_{M-3}$
    f, g = h[-2], h[-1]
    diag[-1] += g * (1.0 + g / f)
    lower[-1] -= g**2 / f
    lower[0] = 0.0  # no m_0 unknown
    upper[-1] = 0.0  # no m_{M-1} unknown
    return h, lower, diag, upper


def _second_derivatives(x: np.ndarray, y: Array) -> Array:
    """Second derivatives :math:`m_k` at the knots of the not-a-knot spline.

    The data ``y`` is real.
    """
    h, lower, diag, upper = _knot_system(x)
    d = jnp.diff(y) / h
    rhs = 6.0 * jnp.diff(d)
    inner = lax.linalg.tridiagonal_solve(
        jnp.asarray(lower), jnp.asarray(diag), jnp.asarray(upper), rhs[:, None]
    )[:, 0]
    m0 = inner[0] * (1.0 + h[0] / h[1]) - inner[1] * (h[0] / h[1])
    mn = inner[-1] * (1.0 + h[-1] / h[-2]) - inner[-2] * (h[-1] / h[-2])
    return jnp.concatenate([m0[None], inner, mn[None]])


def _spline_real(x: np.ndarray, y: Array, xq, outside: str, order: int) -> Array:
    """Value (order 0) or derivative (1, 2) of the real spline, with continuation."""
    m = _second_derivatives(x, y)
    xq = jnp.asarray(xq, dtype=jnp.float64)
    lo, hi = float(x[0]), float(x[-1])
    xc = jnp.clip(xq, lo, hi)
    k = jnp.clip(jnp.searchsorted(jnp.asarray(x), xc, side="right") - 1, 0, len(x) - 2)
    xk, xk1 = jnp.asarray(x)[k], jnp.asarray(x)[k + 1]
    h = xk1 - xk
    t0, t1 = xc - xk, xk1 - xc
    y0, y1, m0, m1 = y[k], y[k + 1], m[k], m[k + 1]
    a0 = y0 / h - m0 * h / 6.0
    a1 = y1 / h - m1 * h / 6.0
    d1 = (-m0 * t1**2 + m1 * t0**2) / (2.0 * h) - a0 + a1
    below, above = xq < lo, xq > hi
    if order == 2:
        d2 = (m0 * t1 + m1 * t0) / h
        return jnp.where(below | above, 0.0, d2) if outside == "linear" else d2
    if order == 1:
        return d1 if outside == "linear" else jnp.where(below | above, 0.0, d1)
    val = (m0 * t1**3 + m1 * t0**3) / (6.0 * h) + a0 * t1 + a1 * t0
    # edge values are the samples themselves, so a held value is exact
    val = jnp.where(xq <= lo, y[0], jnp.where(xq >= hi, y[-1], val))
    if outside == "linear":
        val = val + d1 * (xq - xc)
    return val


@dataclass(frozen=True, eq=False)
class Tabulated:
    r"""A function of absolute angular frequency known on :math:`M\ge4` samples.

    Inside :math:`[\omega_\min,\omega_\max]` it is the cubic spline with not-a-knot
    ends (the default interpolant of ``scipy.interpolate.CubicSpline``),
    solved in :math:`O(M)` operations; the knots are static, so the spline is a
    fixed linear map of the samples and differentiable with respect to them.
    A linear interpolant is not offered: its second derivative, which is
    :math:`\beta_2`, would vanish.

    Outside the band, see :meth:`__call__`.

    Args:
        omega: Sample angular frequencies in rad/s, finite and distinct, in
            any order (sorted here; ``values`` are permuted alike). Static.
        values: The samples, a real or complex array of shape ``(M,)``
            (complex only where a field documents it, such as ``gamma``).

    Raises:
        ValueError: :math:`M<4`, a non-finite or repeated frequency, or a shape
            mismatch.
        TypeError: a traced ``omega``.
    """

    omega: np.ndarray
    values: Array

    def __post_init__(self):
        if isinstance(self.omega, Tracer):
            raise TypeError(
                "Tabulated.omega is traced: the sample frequencies are static "
                "(they fix the spline). Build the table outside jit/grad/vmap; "
                "only the values carry gradients."
            )
        w = np.asarray(self.omega, dtype=np.float64)
        v = jnp.asarray(self.values)
        v = v.astype(jnp.complex128 if jnp.iscomplexobj(v) else jnp.float64)
        if w.ndim != 1 or v.shape != w.shape:
            raise ValueError(
                f"omega and values must be 1-D of equal length, got shapes "
                f"{w.shape} and {v.shape}."
            )
        if w.size < _MIN_ROWS:
            raise ValueError(
                f"a Tabulated needs at least {_MIN_ROWS} samples for a cubic "
                f"spline, got {w.size}: add rows, or use Taylor coefficients."
            )
        if not np.all(np.isfinite(w)):
            raise ValueError("Tabulated.omega must be finite (rad/s).")
        order = np.argsort(w, kind="stable")
        w = w[order]
        if np.any(np.diff(w) <= 0):
            raise ValueError(
                "Tabulated.omega has repeated frequencies: the spline needs "
                "distinct knots (drop the duplicate rows)."
            )
        object.__setattr__(self, "omega", w)
        object.__setattr__(self, "values", v[order])

    @classmethod
    def from_wavelength(cls, wavelength: ArrayLike, values: ArrayLike) -> "Tabulated":
        r"""A table on vacuum wavelengths in m, in any order.

        The angular frequency is :math:`\omega=2\pi c/\lambda`.
        """
        lam = np.asarray(wavelength, dtype=np.float64)
        if not np.all(lam > 0):
            raise ValueError("wavelengths must be positive (metres).")
        return cls(2.0 * math.pi * _C / lam, jnp.asarray(values))

    def replace(self, **changes) -> "Tabulated":
        """A copy with some fields changed (re-validated)."""
        return dataclasses.replace(self, **changes)

    def __repr__(self) -> str:
        lo, hi = self.band
        kind = "complex" if jnp.iscomplexobj(self.values) else "real"
        return (
            f"Tabulated({self.omega.size} samples, "
            f"band={quantity(lo, 1e-12 / (2 * math.pi), 'THz')} to "
            f"{quantity(hi, 1e-12 / (2 * math.pi), 'THz')}, {kind} values)"
        )

    @property
    def band(self) -> tuple[float, float]:
        r"""The sampled band :math:`(\omega_\min,\omega_\max)` in rad/s."""
        return float(self.omega[0]), float(self.omega[-1])

    def __call__(
        self, omega: ArrayLike, *, outside: Literal["linear", "constant"] = "linear"
    ) -> Array:
        r"""The spline at angular frequencies ``omega`` (rad/s), same shape.

        Outside the band, ``outside="linear"`` continues the value with the
        edge slope (:math:`C^1`, the rule for a propagation constant: no dispersion
        is invented where nothing is known), and ``"constant"`` holds the edge
        value (the rule for an attenuation, which a slope could turn into
        gain). Real and imaginary parts of complex values are splined
        separately.
        """
        return self._eval(omega, outside, 0)

    def derivative(
        self,
        omega: ArrayLike,
        order: int = 1,
        *,
        outside: Literal["linear", "constant"] = "linear",
    ) -> Array:
        r"""The derivative of order 1 or 2 of :meth:`__call__` in :math:`\omega`."""
        if order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, got {order!r}.")
        return self._eval(omega, outside, order)

    def _eval(self, omega, outside, order):
        if outside not in ("linear", "constant"):
            raise ValueError(
                f"outside must be 'linear' or 'constant', got {outside!r}."
            )
        if jnp.iscomplexobj(self.values):
            re = _spline_real(self.omega, self.values.real, omega, outside, order)
            im = _spline_real(self.omega, self.values.imag, omega, outside, order)
            return re + 1j * im
        return _spline_real(self.omega, self.values, omega, outside, order)


register_fields(Tabulated, ("values",))
