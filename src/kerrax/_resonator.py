"""The resonator, its pump and detuning scan, and the initial fields of the LLE."""

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from kerrax._constants import HBAR, C
from kerrax._format import number, quantity
from kerrax._grid import Grid
from kerrax._pytree import register_fields
from kerrax._tabulated import Tabulated
from kerrax._waveguide import Waveguide

if TYPE_CHECKING:
    from kerrax._coupled_mode import CoupledModeParameters


def _is_concrete(tree) -> bool:
    """True when no leaf of ``tree`` is a JAX tracer."""
    return not any(isinstance(x, Tracer) for x in jax.tree_util.tree_leaves(tree))


def _real_scalar(name: str, value) -> Array:
    """A real 0-d float64 array (traced or concrete)."""
    arr = jnp.asarray(value)
    if jnp.iscomplexobj(arr):
        raise TypeError(f"{name} must be real, got a complex value.")
    if arr.ndim != 0:
        raise ValueError(f"{name} must be a real scalar, got shape {arr.shape}.")
    return arr.astype(jnp.float64)


@dataclass(frozen=True, kw_only=True, eq=False)
class Resonator:
    r"""A closed loop of waveguide with one point coupler: the device of the LLE.

    The round-trip time is :math:`t_R=L\beta_1`. A table dispersion defines
    :math:`\beta_1=\beta'(\omega_0)` at the carrier; a Taylor dispersion starts at
    :math:`\beta_2`, so the group index gives :math:`t_R=Ln_g/c`. Every field is a
    traced leaf; derivatives are taken at fixed :math:`\theta` and, for Taylor, fixed
    :math:`n_g`.

    Args:
        waveguide: The guide of the loop (dispersion, loss :math:`\alpha`,
            :math:`\gamma`, Raman, shock).
        length: Round-trip length :math:`L` in m, positive and finite.
        coupling: Power coupling :math:`\theta\in(0,1)` per pass, a scalar.
        group_index: :math:`n_g=c\beta_1`, required for a Taylor dispersion and
            refused for a table.

    Raises:
        TypeError: ``waveguide`` is not a :class:`~kerrax.Waveguide`, a complex
            number, or a :class:`~kerrax.Tabulated` coupling.
        ValueError: a non-scalar value, :math:`L\le0` or non-finite, :math:`\theta\notin
            (0,1)`, :math:`n_g\le0`, a missing or surplus ``group_index``.
    """

    waveguide: Waveguide
    length: Array
    coupling: Array
    group_index: Array | None = None

    def __post_init__(self):
        if not isinstance(self.waveguide, Waveguide):
            raise TypeError(
                "waveguide must be a kerrax.Waveguide, got "
                f"{type(self.waveguide).__name__}."
            )
        if isinstance(self.coupling, Tabulated):
            raise TypeError(
                "frequency-dependent coupling is not supported yet: pass a "
                "scalar power coupling theta."
            )
        length = _real_scalar("length", self.length)
        coupling = _real_scalar("coupling", self.coupling)
        if self.group_index is None:
            group_index = None
        else:
            group_index = _real_scalar("group_index", self.group_index)
        table = isinstance(self.waveguide.dispersion, Tabulated)
        if table and group_index is not None:
            raise ValueError(
                "the dispersion table defines beta_1 at the carrier: drop "
                "group_index (a second source could disagree)."
            )
        if not table and group_index is None:
            raise ValueError(
                "a Taylor dispersion starts at beta_2, so the round-trip time "
                "needs group_index n_g = c beta_1: pass group_index (gfem's "
                "Re n_g at the carrier), or use a Tabulated dispersion."
            )
        if _is_concrete(length) and not (
            math.isfinite(float(length)) and float(length) > 0
        ):
            raise ValueError(
                f"length must be positive and finite (m), got {float(length)!r}: "
                "for a 100 um radius ring pass 2 * pi * 100e-6."
            )
        if _is_concrete(coupling) and not 0.0 < float(coupling) < 1.0:
            raise ValueError(
                f"coupling theta must lie in (0, 1) (power per pass), got "
                f"{float(coupling)!r}; the mean-field equation needs theta << 1."
            )
        if (
            group_index is not None
            and _is_concrete(group_index)
            and not (math.isfinite(float(group_index)) and float(group_index) > 0)
        ):
            raise ValueError(
                f"group_index must be positive and finite, got {float(group_index)!r}."
            )
        object.__setattr__(self, "length", length)
        object.__setattr__(self, "coupling", coupling)
        object.__setattr__(self, "group_index", group_index)

    def replace(self, **changes) -> "Resonator":
        """A copy with some fields changed (re-validated)."""
        return dataclasses.replace(self, **changes)

    def __repr__(self) -> str:
        parts = [
            f"waveguide={self.waveguide!r}",
            f"length={quantity(self.length, 1e6, 'µm')}",
            f"coupling={number(self.coupling)}",
        ]
        fc = self.waveguide.carrier_frequency
        if self.group_index is not None:
            parts.append(f"group_index={number(self.group_index)}")
        if _is_concrete(self) and (self.group_index is not None or fc is not None):
            tr = float(_round_trip_time(self, 2 * math.pi * (fc or 0.0)))
            parts.append(f"round_trip_time={tr * 1e12:.6g} ps")
            parts.append(f"free_spectral_range={1e-9 / tr:.6g} GHz")
        return "Resonator(" + ", ".join(parts) + ")"

    def grid(self, n_modes: int, *, carrier_frequency: float | None = None) -> Grid:
        r"""The grid with one bin per resonance: :math:`T_w=t_R` at the carrier.

        Args:
            n_modes: Number of modes (grid points) :math:`N\ge2`.
            carrier_frequency: Carrier in Hz; defaults to the waveguide's.

        Returns:
            ``Grid.from_frequency(n_modes, t_R, f_0)``, with :math:`t_R` evaluated at
            the carrier.

        Raises:
            ValueError: no carrier anywhere, a grid outside the carrier or the
                dispersion table (fewer modes or a wider table).
            TypeError: a traced resonator; the grid is static.
        """
        if not _is_concrete(self):
            raise TypeError(
                "Resonator.grid needs concrete values: a grid is static, so build "
                "it outside jit/grad/vmap from the nominal resonator."
            )
        f0 = (
            self.waveguide.carrier_frequency
            if carrier_frequency is None
            else carrier_frequency
        )
        if f0 is None:
            raise ValueError(
                "no carrier: the waveguide has no carrier_frequency; pass "
                "Resonator.grid(n_modes, carrier_frequency=...) in Hz."
            )
        probe = Grid.from_frequency(n_modes, 1.0, f0)
        tr = float(_round_trip_time(self, probe.omega0))
        grid = probe.replace(time_window=tr)
        self.waveguide._check_grid(grid)  # noqa: SLF001
        _check_table_band(self, grid)
        return grid

    @classmethod
    def from_coupled_mode(
        cls,
        params=None,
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
        raman=None,
        shock_time: ArrayLike | None = None,
    ) -> "Resonator":
        r"""The resonator of coupled-mode numbers, an exact rescaling.

        Every rate is in rad/s (a gfem table in :math:`2\pi\times` GHz is multiplied
        by :math:`2\pi\times10^9`). With :math:`t_R=2\pi/D_1`:

        .. math::

            n_g=\frac{ct_R}{L},\quad\beta_k=-\frac{t_RD_k}{LD_1^k},\quad
            \gamma=\frac{g_0t_R^2}{\hbar\omega_0L},\quad\alpha=\frac{\kappa_0t_R}{L},
            \quad\theta=\kappa_\mathrm{ex}t_R.

        :math:`g_0` uses the group index: the stored energy per round trip is
        :math:`t_RP`. Herr's :math:`n_0` form is :math:`g_0(n_g/n_0)^2`. The LLE does
        not depend on :math:`L` at fixed numbers; it makes the per-length values
        physical. Derivatives are taken at the resulting :math:`\theta` and :math:`n_g`.

        Args:
            params: A :class:`~kerrax.CoupledModeParameters` supplying every
                number (then only ``length``, ``raman`` and ``shock_time`` may
                follow); the dispersion is its :math:`D_\mathrm{int}` table.
            carrier_frequency: Pumped resonance in Hz (static).
            d1: :math:`D_1` in rad/s.
            g0: :math:`g_0` in rad/s; complex for two-photon loss
                (:math:`\mathrm{Im}\,g_0\ge0`).
            intrinsic_linewidth: :math:`\kappa_0` in rad/s.
            external_linewidth: :math:`\kappa_\mathrm{ex}` in rad/s.
            length: Round-trip length :math:`L` in m.
            dispersion: :math:`(D_2,D_3,\dots)` in rad/s: a Taylor dispersion.
            integrated_dispersion: :math:`D_\mathrm{int}(\mu)` in rad/s, shape
                ``(M,)`` with :math:`M\ge4`, in FFT order, round-trip definition (see
                :class:`~kerrax.CoupledModeParameters`): a table on the nodes
                :math:`\omega_0+\mu D_1`. Needs a concrete ``d1``.
            raman: A Raman response, or ``None``.
            shock_time: Self-steepening time in s, or ``None``.

        Raises:
            ValueError: both or neither of ``dispersion`` and
                ``integrated_dispersion``, :math:`D_\mathrm{int}(0)\ne0`,
                :math:`\theta\notin(0,1)`, or ``params`` with explicit numbers.
            TypeError: a missing number, or a traced ``d1`` with a table.
        """
        from kerrax._coupled_mode import from_coupled_mode

        return from_coupled_mode(
            params,
            carrier_frequency=carrier_frequency,
            d1=d1,
            g0=g0,
            intrinsic_linewidth=intrinsic_linewidth,
            external_linewidth=external_linewidth,
            length=length,
            dispersion=dispersion,
            integrated_dispersion=integrated_dispersion,
            raman=raman,
            shock_time=shock_time,
        )

    def coupled_mode_parameters(self, grid: Grid) -> "CoupledModeParameters":
        r"""The coupled-mode numbers at the carrier of ``grid``.

        The inverse of :meth:`from_coupled_mode`: the round trip through
        ``integrated_dispersion`` is exact to rounding (about :math:`10^{-13}` of
        :math:`\max|D_\mathrm{int}|` for a table, whose :math:`t_R` is the spline
        slope).

        Args:
            grid: The resonator's grid (``resonator.grid(n_modes)``).

        Returns:
            A :class:`~kerrax.CoupledModeParameters`; ``integrated_dispersion``
            has the grid's :math:`N` values.

        Raises:
            ValueError: a grid the resonator refuses (carrier, window, or a
                table that does not cover it).
        """
        from kerrax._coupled_mode import coupled_mode_parameters

        return coupled_mode_parameters(self, grid)


register_fields(Resonator, ("waveguide", "length", "coupling", "group_index"))


@dataclass(frozen=True, kw_only=True, eq=False)
class DetuningScan:
    r"""A detuning varying linearly in slow time between knots, held outside them.

    Piecewise linear through the points :math:`(t_k,\omega_0-\omega_p)_k` and constant
    before the first and after the last knot. A repeated knot is a jump. Knots
    and values are traced leaves; traced knots are not checked, and a decreasing
    traced knot gives NaN (the failure then names this scan).

    Args:
        t: Knot times in s of slow time, shape ``(k,)`` with :math:`k\ge1`, finite and
            non-decreasing.
        detuning: Detuning :math:`\omega_0-\omega_p` at the knots in rad/s, same
            shape; positive is red.

    Raises:
        ValueError: shapes that differ or are not 1-D non-empty, or concrete
            knots that are not finite and non-decreasing.
    """

    t: Array
    detuning: Array

    def __post_init__(self):
        t = jnp.asarray(self.t)
        det = jnp.asarray(self.detuning)
        if jnp.iscomplexobj(t) or jnp.iscomplexobj(det):
            raise TypeError("DetuningScan knots and detuning must be real.")
        t, det = t.astype(jnp.float64), det.astype(jnp.float64)
        if t.ndim != 1 or t.shape[0] < 1:
            raise ValueError(
                f"DetuningScan.t must have shape (k,) with k >= 1, got {t.shape}."
            )
        if det.shape != t.shape:
            raise ValueError(
                f"DetuningScan.t and detuning must have the same shape, got "
                f"{t.shape} and {det.shape}."
            )
        if _is_concrete(t):
            tn = np.asarray(t)
            if not np.all(np.isfinite(tn)):
                raise ValueError("DetuningScan.t must be finite (seconds).")
            if np.any(np.diff(tn) < 0):
                raise ValueError(
                    "DetuningScan.t must be non-decreasing: sort the knots (a "
                    "repeated knot is a jump)."
                )
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "detuning", det)

    def replace(self, **changes) -> "DetuningScan":
        """A copy with some fields changed (re-validated)."""
        return dataclasses.replace(self, **changes)


register_fields(DetuningScan, ("t", "detuning"))


@dataclass(frozen=True, kw_only=True, eq=False)
class Pump:
    r"""The continuous-wave drive of a resonator: power and detuning.

    The pump field in the bus is :math:`E_\mathrm{in}=\sqrt P` (real). The detuning is
    the offset of the pumped resonance above the pump, :math:`\omega_0-\omega_p`, so a
    derivative with respect to :math:`L`, :math:`n_g` or :math:`\beta` is taken at a
    fixed offset from the resonance. The absolute pump wavelength is not modelled.

    Args:
        power: Pump power :math:`P\ge0` in W (zero gives a cold-cavity ring-down).
        detuning: :math:`\omega_0-\omega_p` in rad/s, positive red; a scalar or a
            :class:`~kerrax.DetuningScan`.

    Raises:
        ValueError: a negative or non-scalar power, or a non-scalar detuning.
        TypeError: a complex value.
    """

    power: Array
    detuning: Array | DetuningScan

    def __post_init__(self):
        power = _real_scalar("power", self.power)
        if _is_concrete(power) and not float(power) >= 0.0:
            raise ValueError(f"power must be >= 0 (W), got {float(power)!r}.")
        if isinstance(self.detuning, DetuningScan):
            detuning = self.detuning
        else:
            detuning = _real_scalar("detuning", self.detuning)
        object.__setattr__(self, "power", power)
        object.__setattr__(self, "detuning", detuning)

    def replace(self, **changes) -> "Pump":
        """A copy with some fields changed (re-validated)."""
        return dataclasses.replace(self, **changes)

    def __repr__(self) -> str:
        if isinstance(self.detuning, DetuningScan):
            det = f"scan over {self.detuning.t.shape[0]} knots"
        else:
            det = quantity(self.detuning, 1e-9, "Grad/s")
        return f"Pump(power={quantity(self.power, 1e3, 'mW')}, detuning={det})"

    @classmethod
    def from_normalised(
        cls,
        resonator: Resonator,
        grid: Grid,
        *,
        normalised_pump: ArrayLike,
        normalised_detuning: ArrayLike,
    ) -> "Pump":
        r"""A pump from the normalised pump :math:`f` and detuning :math:`\zeta_0`.

        :math:`\omega_0-\omega_p=\zeta_0\kappa/2` and
        :math:`P=f^2\alpha_\mathrm{tot}^3/(L\,\mathrm{Re}\,\gamma\,\theta)`, with the
        resonator's :math:`\kappa` and :math:`\alpha_\mathrm{tot}` at the carrier. It is
        a
        convenience: a gradient taken through this constructor holds :math:`f` and
        :math:`\zeta_0` fixed, not the power and detuning.

        Args:
            resonator: The resonator.
            grid: Its grid (the carrier).
            normalised_pump: :math:`f` (not :math:`f^2`).
            normalised_detuning: :math:`\zeta_0=2(\omega_0-\omega_p)/\kappa`.
        """
        f = jnp.asarray(normalised_pump, dtype=jnp.float64)
        zeta = jnp.asarray(normalised_detuning, dtype=jnp.float64)
        a_tot = _alpha_tot(resonator, grid)
        re_gamma = jnp.real(resonator.waveguide._gamma_at_carrier(grid))  # noqa: SLF001
        power = f**2 * a_tot**3 / (resonator.length * re_gamma * resonator.coupling)
        return cls(power=power, detuning=zeta * _kappa(resonator, grid) / 2)

    def normalised(self, resonator: Resonator, grid: Grid) -> tuple[Array, Array]:
        r"""The normalised pump :math:`f` and detuning :math:`\zeta_0`, as 0-d arrays.

        :math:`f=\sqrt{\mathrm{Re}\,\gamma\,L\,\theta P/\alpha_\mathrm{tot}^3}` and
        :math:`\zeta_0=2(\omega_0-\omega_p)/\kappa`.

        Raises:
            ValueError: the detuning is a :class:`~kerrax.DetuningScan`.
        """
        if isinstance(self.detuning, DetuningScan):
            raise ValueError(  # noqa: TRY004  a value the pump cannot normalise
                "a DetuningScan has no single normalised detuning: evaluate "
                "Pump(power=..., detuning=scan.detuning[k]) at a knot."
            )
        a_tot = _alpha_tot(resonator, grid)
        re_gamma = jnp.real(resonator.waveguide._gamma_at_carrier(grid))  # noqa: SLF001
        f = jnp.sqrt(
            re_gamma * resonator.length * resonator.coupling * self.power / a_tot**3
        )
        return f, 2 * self.detuning / _kappa(resonator, grid)


register_fields(Pump, ("power", "detuning"))


# ---- numbers every later stage reuses (traced where the resonator is traced)


def _round_trip_time(resonator: Resonator, omega0) -> Array:
    r"""The round-trip time :math:`t_R=L\beta_1` in s.

    It is :math:`Ln_g/c` (Taylor) or :math:`L\beta'(\omega_0)` (table).
    """
    if resonator.group_index is not None:
        return resonator.length * resonator.group_index / C
    return resonator.length * resonator.waveguide.dispersion.derivative(omega0)  # ty: ignore[unresolved-attribute]


def _alpha_at_carrier(resonator: Resonator, grid: Grid) -> Array:
    r"""The power attenuation :math:`\alpha(\omega_0)` in 1/m."""
    alpha = resonator.waveguide.alpha
    if isinstance(alpha, Tabulated):
        return alpha(grid.omega0, outside="constant")
    return alpha


def _alpha_tot(resonator: Resonator, grid: Grid) -> Array:
    r"""The round-trip field loss :math:`\alpha_\mathrm{tot}=(\alpha L+\theta)/2`."""
    return (
        _alpha_at_carrier(resonator, grid) * resonator.length + resonator.coupling
    ) / 2


def _kappa(resonator: Resonator, grid: Grid) -> Array:
    r"""The loaded linewidth :math:`\kappa=2\alpha_\mathrm{tot}/t_R` in rad/s."""
    return 2 * _alpha_tot(resonator, grid) / _round_trip_time(resonator, grid.omega0)


def _delta0(resonator: Resonator, grid: Grid, detuning) -> Array:
    r"""The round-trip detuning phase :math:`\delta_0=t_R(\omega_0-\omega_p)`."""
    return _round_trip_time(resonator, grid.omega0) * detuning


def _check_table_band(resonator: Resonator, grid: Grid) -> None:
    r"""Refuse a grid reaching beyond a dispersion table by more than :math:`\pi/T_w`.

    Outside the table the spline continues :math:`\beta` linearly, which is wrong
    physics in a ring where every bin is a resonance. Half a mode spacing is the
    slack the bin-labelling rule already allows, so a jitter of the spline slope
    in :math:`t_R` never trips it. Concrete values only.
    """
    table = resonator.waveguide.dispersion
    if not isinstance(table, Tabulated):
        return
    lo, hi = table.band
    om = grid.omega0 + grid.offset_omega
    half = math.pi / grid.time_window
    if lo - float(np.min(om)) > half or float(np.max(om)) - hi > half:
        raise ValueError(
            f"the grid spans [{float(np.min(om)):.6e}, {float(np.max(om)):.6e}] "
            f"rad/s but the dispersion table covers only [{lo:.6e}, {hi:.6e}] "
            "rad/s (beyond half a mode spacing): outside it beta would be "
            "continued linearly, which is wrong in a ring. Use fewer modes or a "
            "wider table."
        )


def _check_resonator_grid(
    resonator: Resonator, grid: Grid, field: ArrayLike | None = None
) -> None:
    r"""The checks every resonator run makes before it starts.

    The field has shape ``(N,)``; the waveguide accepts the grid (carrier and
    tables); on concrete values, :math:`|T_w/t_R-1|<1/N` so that bin :math:`\mu` is the
    bin nearest resonance :math:`\mu`, and a table dispersion covers the grid band.
    Traced values skip the concrete checks. Never checks the Raman window: in a
    ring the periodic convolution over a round trip is physical.
    """
    n = grid.n_points
    if field is not None and jnp.shape(field) != (n,):
        raise ValueError(
            f"the field must have shape ({n},), one value per grid point, got "
            f"{tuple(jnp.shape(field))}."
        )
    resonator.waveguide._check_grid(grid)  # noqa: SLF001
    if not _is_concrete(resonator):
        return
    # a resonator closed over inside a jit trace has concrete leaves, but the
    # arithmetic on them would trace: evaluate it now
    with jax.ensure_compile_time_eval():
        tr = float(_round_trip_time(resonator, grid.omega0))
    mismatch = abs(grid.time_window / tr - 1.0)
    if mismatch * n >= 1.0:
        raise ValueError(
            f"the grid window T_w={grid.time_window:.9g} s differs from the "
            f"round-trip time t_R={tr:.9g} s by |T_w/t_R-1|={mismatch:.3g} "
            f">= 1/N={1.0 / n:.3g}: some bin would sit nearer the next resonance "
            "than its own, so mode labels would be wrong. Build the grid with "
            "resonator.grid(n_modes)."
        )
    _check_table_band(resonator, grid)


# ---- initial fields


def vacuum_noise(resonator: Resonator, grid: Grid, *, key: Array) -> Array:
    r"""Vacuum noise: half a photon per mode with uniform random phases.

    :math:`|\tilde E_\mu|^2=\hbar\omega_\mu/(2t_R)` with
    :math:`\omega_\mu=\omega_0+\Omega_\mu` and :math:`\tilde E=\mathrm{ifft}(E)`, so
    :math:`t_R\sum_\mu|\tilde E_\mu|^2` is half a photon energy per mode. The same
    ``key`` gives the same field.

    Args:
        resonator: The resonator.
        grid: Its grid.
        key: A JAX random key.

    Returns:
        The intracavity field :math:`E` in :math:`\sqrt{\mathrm W}`, complex128, shape
        ``(N,)``.
    """
    omega = jnp.maximum(
        jnp.asarray(grid.omega), 0.0
    )  # modes below zero frequency carry none
    tr = _round_trip_time(resonator, grid.omega0)
    amp = jnp.sqrt(HBAR * omega / (2 * tr))
    phase = jax.random.uniform(key, (grid.n_points,), maxval=2 * math.pi)
    return jnp.fft.fft(amp * jnp.exp(1j * phase))


def homogeneous_state(
    resonator: Resonator,
    grid: Grid,
    pump: Pump,
    *,
    branch: Literal["lower", "middle", "upper"] = "upper",
) -> Array:
    r"""The flat steady state of the LLE with two-photon loss.

    With :math:`\rho=|E|^2`, :math:`a=\alpha_\mathrm{tot}`,
    :math:`b=L\,\mathrm{Im}\,\gamma`, :math:`g=L\,\mathrm{Re}\,\gamma` and
    :math:`d=\delta_0`, the flat field :math:`E=\sqrt{\theta P}/[a+b\rho+i(d-g\rho)]`
    needs

    .. math::

        (b^2+g^2)\rho^3+2(ab-dg)\rho^2+(a^2+d^2)\rho-\theta P=0 .

    The roots come from ``jnp.roots`` under ``stop_gradient`` followed by two
    Newton steps, the second taken from the differentiated result of the first,
    which gives the exact derivative at the root to second order (the Hessian).
    Inside the bistable range the three real roots are the branches, in
    increasing power; outside it ``"lower"`` and ``"upper"`` are the same single
    root and ``"middle"`` is NaN (a value, not an error, so tracing works).

    Args:
        resonator: The resonator.
        grid: Its grid.
        pump: The pump, with a scalar detuning.
        branch: ``"lower"``, ``"middle"`` or ``"upper"``.

    Returns:
        The field :math:`E` in :math:`\sqrt{\mathrm W}`, complex128, shape ``(N,)``.

    Raises:
        ValueError: a :class:`~kerrax.DetuningScan` pump or an unknown branch.
    """
    if branch not in ("lower", "middle", "upper"):
        raise ValueError(
            f"branch must be 'lower', 'middle' or 'upper', got {branch!r}."
        )
    if isinstance(pump.detuning, DetuningScan):
        raise ValueError(  # noqa: TRY004  a value the state cannot be built from
            "homogeneous_state needs a scalar detuning: pass the scan's value at "
            "the time of interest."
        )
    gam = jnp.asarray(resonator.waveguide._gamma_at_carrier(grid), complex)  # noqa: SLF001
    a = _alpha_tot(resonator, grid)
    b = jnp.imag(gam) * resonator.length
    g = jnp.real(gam) * resonator.length
    d = _delta0(resonator, grid, pump.detuning)
    drive2 = resonator.coupling * pump.power
    coeffs = jnp.stack([b**2 + g**2, 2 * (a * b - d * g), a**2 + d**2, -drive2])
    rho = _cubic_branch(coeffs, branch)
    return jnp.full(
        (grid.n_points,),
        jnp.sqrt(drive2) / ((a + b * rho) + 1j * (d - g * rho)),
        dtype=jnp.complex128,
    )


def _cubic_branch(coeffs: Array, branch: str) -> Array:
    """The real root ``branch`` of :math:`c_3x^3+c_2x^2+c_1x+c_0` (NaN if absent)."""
    c3, c2, c1, c0 = coeffs
    stopped = jax.lax.stop_gradient(coeffs)
    cubic = stopped[0] != 0  # no Kerr and no two-photon loss: the equation is linear
    safe = stopped.at[0].set(jnp.where(cubic, stopped[0], 1.0))
    roots = jnp.roots(safe, strip_zeros=False)
    # a real root has a vanishing imaginary part relative to the largest root; the
    # threshold sits far above the eigenvalue round-off and far below the
    # splitting of a pair that has just left the real axis
    scale = jnp.max(jnp.abs(roots))
    real = jnp.where(jnp.abs(roots.imag) < 1e-8 * scale, roots.real, jnp.nan)
    real = jnp.sort(real)  # NaNs last
    n_real = jnp.sum(jnp.isfinite(real))
    linear_root = -stopped[3] / stopped[2]
    three = cubic & (n_real == 3)
    lower = jnp.where(cubic, real[0], linear_root)
    upper = jnp.where(three, real[2], lower)
    middle = jnp.where(three, real[1], jnp.nan)
    root = {"lower": lower, "middle": middle, "upper": upper}[branch]
    root = jax.lax.stop_gradient(root)

    def poly(x):
        return ((c3 * x + c2) * x + c1) * x + c0

    def slope(x):
        return (3 * c3 * x + 2 * c2) * x + c1

    # One Newton step N(x, c) = x - p(x, c)/p'(x, c) from the stopped root x0 has
    # the exact first derivative (the root's own motion drops out because
    # \partial_x N = p p''/p'^2 vanishes at a root) but a wrong second one, which
    # needs the motion of x0 inside \partial_c N. A second step taken from the
    # differentiated first one supplies it: the derivative of its argument is then
    # exact to first order, which is all a Hessian takes. The value changes by
    # round-off only.
    first = root - poly(root) / slope(root)
    return first - poly(first) / slope(first)
