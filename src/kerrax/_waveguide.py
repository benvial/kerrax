"""The waveguide: dispersion, nonlinearity, loss and the linear operator."""

import dataclasses
import math
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from kerrax._format import quantity
from kerrax._gfem import gfem_parameters, gfem_parameters_from_arrays
from kerrax._grid import Grid
from kerrax._pytree import register_fields
from kerrax._raman import RamanResponse
from kerrax._tabulated import Tabulated

# Relative disagreement of the waveguide's and the grid's carrier above which
# the Taylor coefficients (exact only at their own carrier) are refused; it is
# far above the round trip of Grid.from_frequency (about 1e-16) and far below
# any physical carrier difference.
_CARRIER_RTOL = 1e-9


def alpha_from_db(db_per_meter: ArrayLike) -> Array:
    r"""Power attenuation :math:`\alpha=\frac{\ln10}{10}\,\alpha_\mathrm{dB}` in 1/m."""
    return jnp.asarray(db_per_meter, dtype=jnp.float64) * (math.log(10.0) / 10.0)


def _is_complex(x) -> bool:
    return bool(jnp.iscomplexobj(x))


def _real_field(name: str, value) -> Array | Tabulated:
    """A real scalar or real Tabulated (dispersion-like fields)."""
    if isinstance(value, Tabulated):
        if _is_complex(value.values):
            raise TypeError(
                f"{name} must be real; pass the loss as alpha (power "
                "attenuation, 1/m), e.g. alpha = 2 Im beta."
            )
        return value
    arr = jnp.asarray(value)
    if _is_complex(arr):
        raise TypeError(
            f"{name} must be real; pass the loss as alpha (power attenuation, "
            "1/m), e.g. alpha = 2 Im beta."
        )
    return arr.astype(jnp.float64)


def _concrete(x) -> bool:
    return not isinstance(x, Tracer)


def _checked_gamma(gam):
    if not isinstance(gam, Tabulated):
        gam = jnp.asarray(gam)
        gam = gam.astype(jnp.complex128 if _is_complex(gam) else jnp.float64)
        if gam.ndim != 0:
            raise ValueError(
                f"gamma must be a scalar or a Tabulated, got shape {gam.shape}."
            )
    im = jnp.imag(gam.values if isinstance(gam, Tabulated) else gam)
    if _concrete(im) and bool(np.any(np.asarray(im) < 0)):
        raise ValueError(
            "Im gamma < 0 is two-photon gain; codes in e^{+i omega t} need "
            "gamma = conj(gamma_plus)."
        )
    return gam


def _check_raman(raman) -> None:
    if raman is not None and not isinstance(raman, RamanResponse):
        raise TypeError(
            f"raman must be a RamanResponse (or None), got {type(raman).__name__}."
        )


def _checked_shock(shock):
    if shock is None:
        return None
    shock = jnp.asarray(shock)
    if _is_complex(shock):
        raise TypeError("shock_time must be real (seconds).")
    shock = shock.astype(jnp.float64)
    if _concrete(shock) and not bool(np.all(np.isfinite(np.asarray(shock)))):
        raise ValueError("shock_time must be finite (seconds).")
    return shock


def _checked_carrier(fc):
    if fc is None:
        return None
    if isinstance(fc, Tracer):
        raise TypeError("carrier_frequency is static: pass a Python float.")
    fc = float(fc)
    if not (math.isfinite(fc) and fc > 0):
        raise ValueError(f"carrier_frequency must be positive (Hz), got {fc!r}.")
    return fc


def _dispersion_text(disp) -> str:
    if isinstance(disp, Tabulated):
        return f"beta(omega) as {disp!r}"
    if isinstance(disp, Tracer):
        return f"<traced> shape {disp.shape}"
    if disp.shape[0] == 0:
        return "none"
    # s$^k$/m to ps$^k$/km
    parts = [
        f"beta_{k + 2}={quantity(c, 1e3 * 1e12 ** (k + 2), f'ps^{k + 2}/km')}"
        for k, c in enumerate(np.asarray(disp))
    ]
    return "[" + ", ".join(parts) + "]"


def _gamma_text(gam) -> str:
    if isinstance(gam, Tabulated):
        return f"gamma(omega) as {gam!r}"
    if isinstance(gam, Tracer) or not jnp.iscomplexobj(gam):
        return quantity(gam, 1e3, "1/(W km)")
    re, im = float(gam.real) * 1e3, float(gam.imag) * 1e3
    return f"({re:.6g}{im:+.6g}j) 1/(W km)"


def _alpha_text(alpha) -> str:
    if isinstance(alpha, Tabulated):
        return f"alpha(omega) as {alpha!r}"
    return quantity(alpha, 1.0, "1/m")


def _shock_text(shock) -> str:
    return "1/omega0" if shock is None else quantity(shock, 1e15, "fs")


def _carrier_text(fc) -> str:
    return "None" if fc is None else quantity(fc, 1e-12, "THz")


@dataclass(frozen=True, kw_only=True, eq=False)
class Waveguide:
    r"""The linear and nonlinear properties of a waveguide.

    The propagation constant enters as :math:`\hat D(\Omega)` in
    :math:`\partial_zA=\hat D A+i\gamma|A|^2A+\dots`, in the frame moving at
    :math:`\beta_1=\mathrm{d}\beta/\mathrm{d}\omega|_{\omega_0}`.

    Args:
        dispersion: Either Taylor coefficients :math:`(\beta_2,\beta_3,\dots)` in
            :math:`\mathrm{s}^k`/m about the grid's carrier (a real 1-D array; empty
            means no dispersion), or a real :class:`~kerrax.Tabulated`
            :math:`\beta(\omega)` in 1/m. Complex values are a ``TypeError``: loss goes
            in ``alpha``.
        gamma: Nonlinear coefficient :math:`\gamma` in 1/(W m), real or complex 0-d,
            or a :class:`~kerrax.Tabulated` (complex values allowed here only;
            read at :math:`\omega_0` only). :math:`\mathrm{Im}\,\gamma<0` would be
            two-photon gain and is a ``ValueError``.
        alpha: Power attenuation :math:`\alpha` in 1/m, a scalar or a
            :class:`~kerrax.Tabulated` (held constant outside its band).
            Negative values are gain.
        raman: A Raman response, or ``None``.
        shock_time: Self-steepening time in s; ``None`` means :math:`1/\omega_0`,
            ``0.0`` switches it off.
        carrier_frequency: Static; the carrier in Hz the coefficients belong
            to. If given, a grid with another carrier (beyond :math:`10^{-9}`
            relative) is refused. ``None`` means no check.

    Raises:
        TypeError: complex dispersion or ``alpha``, or a ``raman`` that is not
            a Raman response.
        ValueError: :math:`\mathrm{Im}\,\gamma<0`, a non-1-D Taylor array, a non-scalar
            ``gamma``/``alpha``, or a bad ``carrier_frequency``.
    """

    dispersion: Array | Tabulated
    gamma: Array | Tabulated
    alpha: Array | Tabulated = 0.0  # ty: ignore[invalid-assignment]
    raman: RamanResponse | None = None
    shock_time: Array | None = None
    carrier_frequency: float | None = None

    def __post_init__(self):
        disp = _real_field("dispersion", self.dispersion)
        if not isinstance(disp, Tabulated) and disp.ndim != 1:
            raise ValueError(
                "Taylor dispersion must be a 1-D array (beta_2, beta_3, ...) "
                f"in s^k/m, got shape {disp.shape}; an empty array means no "
                "dispersion."
            )
        alpha = _real_field("alpha", self.alpha)
        if not isinstance(alpha, Tabulated) and alpha.ndim != 0:
            raise ValueError(
                f"alpha must be a scalar or a Tabulated, got shape {alpha.shape}; "
                "pass Tabulated(grid.omega, samples) for a spectrum."
            )
        _check_raman(self.raman)
        for name, value in (
            ("dispersion", disp),
            ("gamma", _checked_gamma(self.gamma)),
            ("alpha", alpha),
            ("shock_time", _checked_shock(self.shock_time)),
            ("carrier_frequency", _checked_carrier(self.carrier_frequency)),
        ):
            object.__setattr__(self, name, value)

    def replace(self, **changes) -> "Waveguide":
        """A copy with some fields changed (re-validated)."""
        return dataclasses.replace(self, **changes)

    def __repr__(self) -> str:
        return (
            f"Waveguide(dispersion={_dispersion_text(self.dispersion)}, "
            f"gamma={_gamma_text(self.gamma)}, "
            f"alpha={_alpha_text(self.alpha)}, raman={self.raman!r}, "
            f"shock_time={_shock_text(self.shock_time)}, "
            f"carrier_frequency={_carrier_text(self.carrier_frequency)})"
        )

    @classmethod
    def from_gfem(
        cls,
        mode,
        kerr=None,
        *,
        carrier_frequency: float,
        dispersion: Literal["taylor", "table"],
        gamma: ArrayLike | None = None,
        raman: RamanResponse | None = None,
        shock_time: ArrayLike | None = None,
    ) -> "Waveguide":
        r"""A waveguide from a gfem port-mode result and its Kerr coefficients.

        Reads the attributes of ``mode`` (``frequency``, ``gamma``, ``beta_2``,
        ``beta_3``, ``port``, ``mode``) and ``kerr`` (``frequency``,
        ``gamma_nl``, ``port``, ``mode``) without importing gfem; install gfem
        yourself. Everything is converted to kerrax's conventions
        (:math:`\beta=\mathrm{Im}\,\gamma^\mathrm{gfem}`,
        :math:`\alpha=2\,\mathrm{Re}\,\gamma^\mathrm{gfem}`,
        :math:`\beta_k=\mathrm{Re}\,\beta_k^\mathrm{gfem}`, :math:`\gamma_\mathrm{NL}`
        copied). Only the chosen route enters the waveguide, so a gradient never
        touches gfem's :math:`\beta_k` on the table route (gfem refuses those).

        Args:
            mode: A gfem port-mode result.
            kerr: gfem's Kerr coefficients of the same mode, or ``None``.
            carrier_frequency: Hz; must be a row of the mode's frequencies
                (e.g. ``c / 1.55e-6``). Set on the waveguide.
            dispersion: ``"taylor"`` gives :math:`(\beta_2,\beta_3)` and the loss at
                the carrier row; ``"table"`` gives :math:`\beta(\omega)` and
                :math:`\alpha(\omega)` over gfem's band (a not-a-knot spline, continued
                linearly in :math:`\beta` and held in :math:`\alpha` outside it).
                Required.
            gamma: :math:`\gamma_\mathrm{NL}` in 1/(W m) when ``kerr`` is ``None``.
                For a 2D line port, read :math:`|A|^2` as W/m.
            raman: A Raman response, or ``None``.
            shock_time: Self-steepening time in s, or ``None``.

        Raises:
            ValueError: both or neither of ``kerr`` and ``gamma``, a Taylor
                route without ``beta_2``, a carrier that is not a row, or
                ``kerr`` of another mode.
            TypeError: a missing attribute, or a traced frequency.
        """
        params = gfem_parameters(mode, kerr, carrier_frequency=carrier_frequency)
        return cls._from_gfem_parameters(
            params,
            dispersion=dispersion,
            gamma=gamma,
            raman=raman,
            shock_time=shock_time,
        )

    @classmethod
    def from_gfem_arrays(
        cls,
        frequency,
        propagation_constant,
        gamma_nl=None,
        *,
        carrier_frequency: float,
        dispersion: Literal["taylor", "table"],
        beta_2=None,
        beta_3=None,
        gamma: ArrayLike | None = None,
        raman: RamanResponse | None = None,
        shock_time: ArrayLike | None = None,
    ) -> "Waveguide":
        r"""As :meth:`from_gfem`, from arrays in gfem's conventions.

        Args:
            frequency: Row frequencies in Hz (static), shape ``(n,)``.
            propagation_constant: gfem's complex :math:`\gamma=\alpha_f+i\beta` in
                1/m, shape ``(n,)`` (not the nonlinear coefficient).
            gamma_nl: gfem's :math:`\gamma_\mathrm{NL}` per row in 1/(W m), or ``None``.
            carrier_frequency: Hz; must be a row.
            dispersion: ``"taylor"`` or ``"table"`` (required).
            beta_2: gfem's :math:`\beta_2` per row (needed by ``"taylor"``).
            beta_3: gfem's :math:`\beta_3` per row, optional.
            gamma: :math:`\gamma_\mathrm{NL}` when ``gamma_nl`` is ``None``.
            raman: A Raman response, or ``None``.
            shock_time: Self-steepening time in s, or ``None``.

        Raises:
            ValueError: as :meth:`from_gfem`.
        """
        if dispersion == "table":  # the Taylor leaves never enter the computation
            beta_2 = beta_3 = None
        params = gfem_parameters_from_arrays(
            frequency,
            propagation_constant,
            gamma_nl,
            carrier_frequency=carrier_frequency,
            beta_2=beta_2,
            beta_3=beta_3,
        )
        return cls._from_gfem_parameters(
            params,
            dispersion=dispersion,
            gamma=gamma,
            raman=raman,
            shock_time=shock_time,
        )

    @classmethod
    def _from_gfem_parameters(
        cls, params, *, dispersion, gamma, raman, shock_time
    ) -> "Waveguide":
        if dispersion not in ("taylor", "table"):
            raise ValueError(
                f"dispersion must be 'taylor' or 'table', got {dispersion!r}."
            )
        nl = params["nonlinear_coefficient"]
        if nl is not None and gamma is not None:
            raise ValueError(
                "both the gfem Kerr coefficients and gamma were given: pass one."
            )
        if nl is None and gamma is None:
            raise ValueError(
                "no nonlinear coefficient: pass the result of gfem.kerr_nonlinearity "
                "(kerr / gamma_nl), or gamma= in 1/(W m)."
            )
        if dispersion == "taylor":
            coeffs = params["dispersion_coefficients"]
            if coeffs is None:
                raise ValueError(
                    "dispersion='taylor' needs beta_2, which this result lacks "
                    "(a driven result's port mode): use dispersion='table'."
                )
            disp, alpha = coeffs, params["carrier_alpha"]
        else:
            w = params["angular_frequency"]
            disp = Tabulated(w, params["phase_constant"])
            alpha = Tabulated(w, params["alpha"])
        return cls(
            dispersion=disp,
            gamma=nl if gamma is None else gamma,
            alpha=alpha,
            raman=raman,
            shock_time=shock_time,
            carrier_frequency=params["carrier_frequency"],
        )

    def _check_grid(self, grid: Grid) -> None:
        r"""Raise ``ValueError`` if ``grid`` does not suit this waveguide.

        The carrier must agree to :math:`10^{-9}` relative when ``carrier_frequency``
        is set, and :math:`\omega_0` must lie inside any dispersion or :math:`\gamma`
        table (the propagation constant and its slope are read there).
        """
        fc = self.carrier_frequency
        if fc is not None and abs(grid.carrier_frequency - fc) > _CARRIER_RTOL * fc:
            raise ValueError(
                f"the grid carrier {grid.carrier_frequency:.12g} Hz differs from the "
                f"waveguide's {fc:.12g} Hz by more than 1e-9 relative: the "
                "coefficients are exact only at their own carrier. Build the grid "
                "with Grid.from_frequency(n_points, time_window, "
                "waveguide.carrier_frequency)."
            )
        w0 = grid.omega0
        for name in ("dispersion", "gamma"):
            table = getattr(self, name)
            if isinstance(table, Tabulated):
                lo, hi = table.band
                if not lo <= w0 <= hi:
                    raise ValueError(
                        f"the carrier {w0:.6e} rad/s lies outside the {name} table "
                        f"band [{lo:.6e}, {hi:.6e}] rad/s: {name} is read at the "
                        "carrier. Extend the table or move the grid carrier."
                    )

    def _gamma_at_carrier(self, grid: Grid) -> Array:
        r"""The nonlinear coefficient :math:`\gamma(\omega_0)` (0-d) on ``grid``."""
        self._check_grid(grid)
        if isinstance(self.gamma, Tabulated):
            return self.gamma(grid.omega0)
        return self.gamma

    def linear_operator(self, grid: Grid) -> Array:
        r"""The linear operator :math:`\hat D(\Omega_k)` in 1/m.

        Shape ``(N,)``, complex128. For Taylor coefficients, in Horner form,
        :math:`\hat D=i\,\Omega^2\big(\tfrac{\beta_2}{2!}
        +\Omega(\tfrac{\beta_3}{3!}+\dots)\big)-\alpha(\omega_0+\Omega)/2`; for a table
        :math:`\hat D=i[\beta(\omega_0+\Omega)-\beta(\omega_0)-\beta_1\Omega]
        -\alpha(\omega_0+\Omega)/2` with :math:`\beta_1=\beta'(\omega_0)`.
        """
        self._check_grid(grid)
        om = jnp.asarray(grid.offset_omega)
        if isinstance(self.dispersion, Tabulated):
            tab = self.dispersion
            w0 = grid.omega0
            beta = tab(w0 + grid.offset_omega)
            frame = tab(w0) + tab.derivative(w0) * om
            phase = beta - frame
        else:
            coeffs = self.dispersion / jnp.asarray(
                [float(math.factorial(k + 2)) for k in range(self.dispersion.shape[0])]
            )
            acc = jnp.zeros_like(om)
            for k in range(coeffs.shape[0] - 1, -1, -1):
                acc = coeffs[k] + om * acc
            phase = om**2 * acc
        if isinstance(self.alpha, Tabulated):
            alpha = self.alpha(grid.omega, outside="constant")
        else:
            alpha = self.alpha
        return 1j * phase - 0.5 * alpha


register_fields(Waveguide, ("dispersion", "gamma", "alpha", "raman", "shock_time"))
