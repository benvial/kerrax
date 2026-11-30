"""Coupled-mode numbers of a resonator and the exact rescaling to and from them."""

import dataclasses
import math
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from kerrax._constants import HBAR, C
from kerrax._grid import Grid
from kerrax._pytree import register_fields
from kerrax._raman import RamanResponse
from kerrax._resonator import (
    Resonator,
    _alpha_at_carrier,
    _check_resonator_grid,
    _is_concrete,
    _kappa,
    _real_scalar,
    _round_trip_time,
)
from kerrax._tabulated import Tabulated
from kerrax._waveguide import Waveguide


@dataclass(frozen=True, kw_only=True, eq=False)
class CoupledModeParameters:
    r"""The coupled-mode numbers of a resonator at its pumped resonance.

    All rates are in rad/s, like :attr:`kerrax.Grid.omega0`. The integrated
    dispersion is the round-trip one, the quantity the LLE contains:

    .. math::

        D_\mathrm{int}(\mu)=-\frac{L}{t_R}\big[\beta(\omega_0+\mu D_1)-\beta(\omega_0)
        -\beta_1\mu D_1\big],\qquad D_1=\frac{2\pi}{t_R},

    evaluated at :math:`\omega_0+\mu D_1`, not at :math:`\Omega_\mu=2\pi\mu/T_w`, so it
    is a property of the device and does not depend on the window. It equals the
    resonance form :math:`\omega_\mu-\omega_0-D_1\mu` only to first order in
    :math:`\beta_2\Omega/\beta_1`: a measured :math:`D_\mathrm{int}` passed to
    :meth:`kerrax.Resonator.from_coupled_mode` is taken as the round-trip one.

    Args:
        carrier_frequency: Pumped resonance :math:`\omega_0/2\pi` in Hz (static).
        round_trip_time: :math:`t_R` in s.
        d1: :math:`D_1=2\pi/t_R` in rad/s.
        d2: :math:`D_2=-L\beta_2D_1^2/t_R` in rad/s (:math:`>0` anomalous).
        integrated_dispersion: :math:`D_\mathrm{int}(\mu)` in rad/s, shape ``(N,)``
            in FFT order (see :attr:`mode_index`).
        g0: Kerr shift per photon :math:`g_0=\hbar\omega_0\gamma L/t_R^2` in rad/s,
            complex when :math:`\gamma` is (the imaginary part is two-photon loss).
        linewidth: Loaded linewidth :math:`\kappa=\kappa_0+\kappa_\mathrm{ex}` in rad/s.
        intrinsic_linewidth: :math:`\kappa_0=\alpha(\omega_0)L/t_R` in rad/s.
        external_linewidth: :math:`\kappa_\mathrm{ex}=\theta/t_R` in rad/s.
    """

    carrier_frequency: float
    round_trip_time: Array
    d1: Array
    d2: Array
    integrated_dispersion: Array
    g0: Array
    linewidth: Array
    intrinsic_linewidth: Array
    external_linewidth: Array

    def replace(self, **changes) -> "CoupledModeParameters":
        """A copy with some fields changed."""
        return dataclasses.replace(self, **changes)

    @property
    def free_spectral_range(self) -> Array:
        r""":math:`D_1/2\pi=1/t_R` in Hz."""
        return self.d1 / (2 * math.pi)

    @property
    def mode_index(self) -> np.ndarray:
        r"""The mode numbers :math:`\mu` of :attr:`integrated_dispersion`, FFT order."""
        n = self.integrated_dispersion.shape[-1]
        return np.rint(np.fft.fftfreq(n, 1.0 / n)).astype(np.int64)

    @property
    def threshold_power(self) -> Array:
        r""":math:`P_\mathrm{th}=\kappa^2\hbar\omega_0/(8\eta\,\mathrm{Re}\,g_0)` in W.

        With :math:`\eta=\kappa_\mathrm{ex}/\kappa`; equal to
        :math:`\alpha_\mathrm{tot}^3/(\mathrm{Re}\,\gamma L\theta)`.
        """
        eta = self.external_linewidth / self.linewidth
        omega0 = 2 * math.pi * self.carrier_frequency
        return self.linewidth**2 * HBAR * omega0 / (8 * eta * jnp.real(self.g0))


register_fields(
    CoupledModeParameters,
    (
        "round_trip_time",
        "d1",
        "d2",
        "integrated_dispersion",
        "g0",
        "linewidth",
        "intrinsic_linewidth",
        "external_linewidth",
    ),
)


def _mode_numbers(n: int) -> np.ndarray:
    return np.rint(np.fft.fftfreq(n, 1.0 / n))


def coupled_mode_parameters(resonator: Resonator, grid: Grid) -> CoupledModeParameters:
    """The numbers of ``resonator`` at the carrier of ``grid`` (see the method)."""
    _check_resonator_grid(resonator, grid)
    omega0 = grid.omega0
    length = resonator.length
    tr = _round_trip_time(resonator, omega0)
    d1 = 2 * math.pi / tr
    wg = resonator.waveguide
    omega = d1 * jnp.asarray(_mode_numbers(grid.n_points))
    if isinstance(wg.dispersion, Tabulated):
        tab = wg.dispersion
        # The frame term uses the offset of the rounded abscissa, not mu D_1: their
        # difference (up to half an ulp of omega_0) times beta_1 would otherwise
        # leave a linear term in D_int.
        w = omega0 + omega
        phase = tab(w) - tab(omega0) - tab.derivative(omega0) * (w - omega0)
        beta2 = tab.derivative(omega0, 2)
    else:
        n_k = wg.dispersion.shape[0]
        coeffs = wg.dispersion / jnp.asarray(
            [float(math.factorial(k + 2)) for k in range(n_k)]
        )
        acc = jnp.zeros_like(omega)
        for k in range(n_k - 1, -1, -1):
            acc = coeffs[k] + omega * acc
        phase = omega**2 * acc
        beta2 = wg.dispersion[0] if n_k > 0 else jnp.zeros(())
    gamma = wg._gamma_at_carrier(grid)  # noqa: SLF001
    return CoupledModeParameters(
        carrier_frequency=grid.carrier_frequency,
        round_trip_time=tr,
        d1=d1,
        d2=-length * beta2 * d1**2 / tr,
        integrated_dispersion=-(length / tr) * phase,
        g0=HBAR * omega0 * gamma * length / tr**2,
        linewidth=_kappa(resonator, grid),
        intrinsic_linewidth=_alpha_at_carrier(resonator, grid) * length / tr,
        external_linewidth=resonator.coupling / tr,
    )


def _resolve_numbers(params, numbers: dict, dispersion, integrated_dispersion):
    """The numbers from ``params`` or from the keywords, with their errors."""
    if params is not None:
        if any(
            v is not None
            for v in (*numbers.values(), dispersion, integrated_dispersion)
        ):
            raise ValueError(
                "params supplies every number (carrier_frequency, d1, g0, the "
                "linewidths and the integrated dispersion): drop the keywords, "
                "or pass the numbers without params."
            )
        return (
            {
                "carrier_frequency": params.carrier_frequency,
                "d1": params.d1,
                "g0": params.g0,
                "intrinsic_linewidth": params.intrinsic_linewidth,
                "external_linewidth": params.external_linewidth,
            },
            None,
            params.integrated_dispersion,
        )
    missing = [name for name, v in numbers.items() if v is None]
    if missing:
        raise TypeError(
            f"from_coupled_mode needs {', '.join(missing)} (or a "
            "CoupledModeParameters as first argument)."
        )
    if (dispersion is None) == (integrated_dispersion is None):
        raise ValueError(
            "pass exactly one of dispersion=(D_2, D_3, ...) (Taylor) or "
            "integrated_dispersion=D_int(mu) (a table), got "
            f"{'both' if dispersion is not None else 'neither'}."
        )
    return numbers, dispersion, integrated_dispersion


def _table_dispersion(dint_in, d1_value, omega0, tr, length) -> Tabulated:
    r""":math:`\beta` on the nodes :math:`\omega_0+\mu D_1`.

    The values come from the table :math:`D_\mathrm{int}`.
    """
    if math.isnan(d1_value):
        raise TypeError(
            "an integrated_dispersion table sits on the nodes omega_0 + mu "
            "d1, which are static: pass a concrete d1 (a Python float); the "
            "values may be traced."
        )
    dint_static = _is_concrete(dint_in)
    dint = jnp.asarray(dint_in, dtype=jnp.float64)
    if dint.ndim != 1:
        raise ValueError(
            "integrated_dispersion must have shape (M,) in FFT order, got "
            f"shape {dint.shape}."
        )
    if dint_static and float(dint[0]) != 0.0:
        raise ValueError(
            f"D_int(0)={float(dint[0])!r} but D_int(0)=0 by definition: move "
            "it into the detuning."
        )
    if dint.shape[0] < 4:
        raise ValueError(
            "integrated_dispersion needs at least 4 values for a cubic "
            f"spline, got {dint.shape[0]}."
        )
    mu = _mode_numbers(dint.shape[0])
    nodes = omega0 + d1_value * mu
    # The linear part of beta is taken on the rounded nodes (nodes - omega_0 is
    # exact), so the spline reproduces it exactly and its slope at omega_0, which
    # is t_R, is 1/D_1 to rounding. On mu D_1 instead, the node rounding (half an
    # ulp of omega_0 against the spacing D_1) would tilt the slope by about
    # ulp(omega_0)/D_1.
    return Tabulated(nodes, (tr / length) * ((nodes - omega0) - dint))


def from_coupled_mode(
    params: CoupledModeParameters | None = None,
    /,
    *,
    carrier_frequency: float | None = None,
    d1: ArrayLike | None = None,
    g0: ArrayLike | None = None,
    intrinsic_linewidth: ArrayLike | None = None,
    external_linewidth: ArrayLike | None = None,
    length: ArrayLike,
    dispersion: ArrayLike | None = None,
    integrated_dispersion: ArrayLike | None = None,
    raman: RamanResponse | None = None,
    shock_time: ArrayLike | None = None,
) -> Resonator:
    """The resonator of the given coupled-mode numbers (see the method)."""
    numbers, dispersion, integrated_dispersion = _resolve_numbers(
        params,
        {
            "carrier_frequency": carrier_frequency,
            "d1": d1,
            "g0": g0,
            "intrinsic_linewidth": intrinsic_linewidth,
            "external_linewidth": external_linewidth,
        },
        dispersion,
        integrated_dispersion,
    )
    f0 = float(numbers["carrier_frequency"])
    # Concreteness is read on the inputs: inside jit even a Python float becomes a
    # tracer once converted.
    d1_in = numbers["d1"]
    d1_value = float(d1_in) if _is_concrete(d1_in) else math.nan
    if _is_concrete(d1_in) and not (math.isfinite(d1_value) and d1_value > 0):
        raise ValueError(f"d1 must be positive and finite (rad/s), got {d1_value!r}.")
    d1 = _real_scalar("d1", d1_in)
    length = _real_scalar("length", length)
    kappa_0 = _real_scalar("intrinsic_linewidth", numbers["intrinsic_linewidth"])
    kappa_ex = _real_scalar("external_linewidth", numbers["external_linewidth"])
    omega0 = 2 * math.pi * f0
    tr = 2 * math.pi / d1
    gamma = jnp.asarray(numbers["g0"]) * tr**2 / (HBAR * omega0 * length)
    if integrated_dispersion is None:
        d_k = jnp.asarray(dispersion, dtype=jnp.float64)
        if d_k.ndim != 1:
            raise ValueError(
                f"dispersion must be a 1-D array (D_2, ...), got shape {d_k.shape}."
            )
        k = jnp.arange(2, 2 + d_k.shape[0])
        disp = -tr * d_k / (length * d1**k)
        group_index = C * tr / length
    else:
        disp = _table_dispersion(integrated_dispersion, d1_value, omega0, tr, length)
        group_index = None
    waveguide = Waveguide(
        dispersion=disp,
        gamma=gamma,
        alpha=kappa_0 * tr / length,
        raman=raman,
        shock_time=shock_time,  # ty: ignore[invalid-argument-type]
        carrier_frequency=f0,
    )
    return Resonator(
        waveguide=waveguide,
        length=length,
        coupling=kappa_ex * tr,
        group_index=group_index,
    )
