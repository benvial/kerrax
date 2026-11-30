"""The discretisation of a propagation: time window, frequency axis, carrier."""

import dataclasses
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.typing import ArrayLike

from kerrax._constants import C as _C
from kerrax._pytree import register_fields

_LAMBDA_MIN = 1e-8
_LAMBDA_MAX = 1e-3


def _concrete_float(name: str, value) -> float:
    if isinstance(value, Tracer):
        raise TypeError(
            f"Grid.{name} is traced: a grid is the discretisation, not a design "
            "parameter, so it is static. Build the Grid outside jit/grad/vmap "
            "and pass it in."
        )
    return float(value)


@dataclass(frozen=True)
class Grid:
    r"""A periodic time grid with its Fourier axis and carrier.

    The grid has :math:`N` points over the window :math:`T_w`, so :math:`\Delta t=T_w/N`
    (no end point), with the retarded time :math:`T_n=(n-\lfloor N/2\rfloor)\Delta t`
    (the fast time :math:`\tau_n` for a resonator) and the offset frequency
    :math:`\Omega_k=2\pi\,\mathrm{fftfreq}(N,\Delta t)_k` in natural FFT order. The
    carrier is the vacuum wavelength :math:`\lambda_0`; use :meth:`from_frequency` to
    give a frequency instead.

    A grid is static (no pytree leaves): it never carries a gradient and a new
    grid retraces a jitted function.

    Args:
        n_points: Number of points :math:`N\ge2`.
        time_window: Window :math:`T_w` in s, positive.
        carrier_wavelength: Vacuum carrier wavelength :math:`\lambda_0` in m, within
            :math:`[10^{-8},10^{-3}]`.

    Raises:
        ValueError: :math:`N<2`, a non-positive or non-finite window, or a carrier
            wavelength outside the range above.
        TypeError: a traced (jit/grad/vmap) value.
    """

    n_points: int
    time_window: float
    carrier_wavelength: float

    def __post_init__(self):
        if isinstance(self.n_points, Tracer):
            raise TypeError(
                "Grid.n_points is traced: a grid is static. Build the Grid "
                "outside jit/grad/vmap."
            )
        n = int(self.n_points)
        if n != self.n_points or n < 2:
            raise ValueError(
                f"n_points must be an integer >= 2, got {self.n_points!r}: an "
                "FFT grid needs at least two points (powers of two are fastest)."
            )
        tw = _concrete_float("time_window", self.time_window)
        lam = _concrete_float("carrier_wavelength", self.carrier_wavelength)
        if not (math.isfinite(tw) and tw > 0):
            raise ValueError(
                f"time_window must be positive and finite (seconds), got {tw!r}; "
                "for a 10 ps window pass 10e-12."
            )
        if not (_LAMBDA_MIN <= lam <= _LAMBDA_MAX):
            raise ValueError(
                f"carrier_wavelength must lie in [1e-8, 1e-3] m, got {lam!r}: "
                "metres, did you mean 1550e-9?"
            )
        object.__setattr__(self, "n_points", n)
        object.__setattr__(self, "time_window", tw)
        object.__setattr__(self, "carrier_wavelength", lam)

    @classmethod
    def from_frequency(
        cls, n_points: int, time_window: float, carrier_frequency: float
    ) -> "Grid":
        r"""A grid whose carrier is given as a frequency.

        Args:
            n_points: Number of points :math:`N\ge2`.
            time_window: Window in s.
            carrier_frequency: Carrier frequency in Hz (for 193 THz pass
                193e12).

        Raises:
            ValueError: the frequency maps to a wavelength outside
                :math:`[10^{-8},10^{-3}]` m, or the other arguments are invalid.
            TypeError: a traced value.
        """
        f0 = _concrete_float("carrier_frequency", carrier_frequency)
        if not (math.isfinite(f0) and f0 > 0):
            raise ValueError(
                f"carrier_frequency must be positive (Hz), got {f0!r}: for "
                "193 THz pass 193e12."
            )
        return cls(n_points, time_window, _C / f0)

    def replace(self, **changes) -> "Grid":
        """A copy with some fields changed (re-validated)."""
        return dataclasses.replace(self, **changes)

    @property
    def omega0(self) -> float:
        r"""Carrier angular frequency :math:`\omega_0=2\pi c/\lambda_0` in rad/s."""
        return 2.0 * math.pi * _C / self.carrier_wavelength

    @property
    def carrier_frequency(self) -> float:
        r"""Carrier frequency :math:`f_0=c/\lambda_0` in Hz."""
        return _C / self.carrier_wavelength

    @property
    def dt(self) -> float:
        r"""Time step :math:`\Delta t=T_w/N` in s."""
        return self.time_window / self.n_points

    @property
    def time(self) -> np.ndarray:
        r"""Retarded time :math:`T_n` (fast time :math:`\tau_n` for a resonator) in s.

        Increasing, shape ``(N,)``: :math:`T_n=(n-\lfloor N/2\rfloor)\Delta t`.
        """
        n = self.n_points
        return (np.arange(n) - n // 2) * self.dt

    @property
    def offset_omega(self) -> np.ndarray:
        r"""Offset angular frequency :math:`\Omega_k` in rad/s, natural FFT order."""
        return 2.0 * np.pi * np.fft.fftfreq(self.n_points, self.dt)

    @property
    def omega(self) -> np.ndarray:
        r"""Angular frequency :math:`\omega_0+\Omega_k` in rad/s, natural FFT order."""
        return self.omega0 + self.offset_omega

    @property
    def frequency(self) -> np.ndarray:
        r"""Frequency :math:`(\omega_0+\Omega_k)/2\pi` in Hz, natural FFT order."""
        return self.omega / (2.0 * np.pi)

    @property
    def wavelength(self) -> np.ndarray:
        r"""Vacuum wavelength :math:`2\pi c/(\omega_0+\Omega_k)` in m.

        NaN where :math:`\omega_0+\Omega_k\le0`.
        """
        om = self.omega
        out = np.full_like(om, np.nan)
        pos = om > 0
        out[pos] = 2.0 * np.pi * _C / om[pos]
        return out

    def to_spectrum(self, envelope: ArrayLike) -> jax.Array:
        r"""The spectrum of an envelope, in natural FFT order.

        :math:`\tilde A(\Omega_k)=N\Delta t\,\mathrm{ifft}(A)_k\,e^{i\Omega_kT_0}`
        approximates the continuous transform
        :math:`\int A(T)e^{i\Omega T}\,\mathrm{d}T` in
        :math:`\sqrt{\mathrm{W}}\,\mathrm{s}`, with :math:`T_0` the first time sample
        (the phase factor accounts for the centred grid). Applied on the last axis; the
        result is in natural FFT order.
        """
        a = jnp.asarray(envelope, dtype=jnp.complex128)
        n = self.n_points
        t0 = float(self.time[0])
        phase = jnp.exp(1j * self.offset_omega * t0)
        return n * self.dt * jnp.fft.ifft(a, axis=-1) * phase

    def to_envelope(self, spectrum: ArrayLike) -> jax.Array:
        r"""The envelope of a spectrum: inverse of :meth:`to_spectrum` (last axis)."""
        s = jnp.asarray(spectrum, dtype=jnp.complex128)
        n = self.n_points
        t0 = float(self.time[0])
        phase = jnp.exp(-1j * self.offset_omega * t0)
        return jnp.fft.fft(s * phase, axis=-1) / (n * self.dt)

    def __repr__(self) -> str:
        return (
            f"Grid(n_points={self.n_points}, "
            f"time_window={self.time_window * 1e12:.6g} ps, "
            f"carrier={self.carrier_wavelength * 1e9:.6g} nm "
            f"({self.carrier_frequency * 1e-12:.6g} THz), "
            f"dt={self.dt * 1e15:.6g} fs, "
            f"bandwidth=±{np.pi / self.dt * 1e-12 / (2 * np.pi):.6g} THz)"
        )


register_fields(Grid, ())
