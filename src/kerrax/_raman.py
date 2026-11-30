r"""Raman responses :math:`\tilde H_R(\Omega)=\int h_R(t)e^{+i\Omega t}\,\mathrm{d}t`.

Closed forms are evaluated at the grid frequencies (exact on the periodic grid
up to a wrap-around :math:`\sim e^{-T_w/\tau_2}`, differentiable in the times); the
sampled path puts :math:`t=0` at index 0, uses trapezoid weights and normalises by
its own :math:`\tilde H(0)`.
"""

import dataclasses
import functools
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer

from kerrax._format import number, quantity
from kerrax._grid import Grid
from kerrax._pytree import register_fields
from kerrax.errors import RamanWindowWarning


def _positive(name: str, value) -> None:
    if np.ndim(value) != 0:
        raise ValueError(
            f"{name} must be a positive scalar (seconds), got shape {np.shape(value)}."
        )
    if not isinstance(value, Tracer) and not float(value) > 0:
        raise ValueError(f"{name} must be positive (seconds), got {value!r}.")


def _as_float64(obj, *names: str) -> None:
    """Cast the named fields of a frozen dataclass to float64 arrays."""
    for n in names:
        object.__setattr__(obj, n, jnp.asarray(getattr(obj, n), dtype=jnp.float64))


@dataclass(frozen=True, kw_only=True)
class RamanResponse(ABC):
    r"""A Raman response: the shape :math:`\tilde H_R` and its fraction :math:`f_R`.

    Subclass as a frozen dataclass and register it with
    ``jax.tree_util.register_dataclass`` to supply your own response.

    Args:
        fraction: Raman fraction :math:`f_R` of :math:`\mathrm{Re}\,\gamma` (a leaf, so
            gradients reach it).
    """

    fraction: float

    def __post_init__(self):
        _as_float64(self, "fraction")

    def replace(self, **changes):
        """A copy with some fields changed."""
        return dataclasses.replace(self, **changes)

    @abstractmethod
    def transfer_function(self, grid: Grid) -> Array:
        r""":math:`\tilde H_R(\Omega_k)`, shape ``(N,)``, natural order.

        It is normalised to :math:`\tilde H_R(0)=1`.
        """

    @property
    @abstractmethod
    def raman_time(self):
        r""":math:`T_R=f_R\,\partial_\Omega\mathrm{Im}\,\tilde H_R|_0` in s."""

    @property
    @abstractmethod
    def decay_time(self):
        """The longest decay time in s, or ``None`` when unknown."""


def _damped(omega, tau1, tau2):
    # Blow-Wood: $(\tau_1^2+\tau_2^2)/(\tau_1^2(1-i\Omega\tau_2)^2+\tau_2^2)$.
    return (tau1**2 + tau2**2) / (tau1**2 * (1.0 - 1j * omega * tau2) ** 2 + tau2**2)


def _damped_moment(tau1, tau2):
    return 2.0 * tau1**2 * tau2 / (tau1**2 + tau2**2)


@dataclass(frozen=True, kw_only=True)
class DampedOscillator(RamanResponse):
    r""":math:`h_R=\tau_1(\tau_1^{-2}+\tau_2^{-2})e^{-t/\tau_2}\sin(t/\tau_1)`.

    The defaults are Blow-Wood silica; silicon is
    ``DampedOscillator(tau1=10.20e-15, tau2=3.032e-12, fraction=...)``.
    """

    fraction: float = 0.18
    tau1: float = 12.2e-15
    tau2: float = 32e-15

    def __post_init__(self):
        _positive("tau1", self.tau1)
        _positive("tau2", self.tau2)
        _as_float64(self, "fraction", "tau1", "tau2")

    def __repr__(self) -> str:
        return (
            f"DampedOscillator(fraction={number(self.fraction)}, "
            f"tau1={quantity(self.tau1, 1e15, 'fs')}, "
            f"tau2={quantity(self.tau2, 1e15, 'fs')})"
        )

    def transfer_function(self, grid: Grid) -> Array:
        return _damped(jnp.asarray(grid.offset_omega), self.tau1, self.tau2)

    @property
    def raman_time(self):
        return self.fraction * _damped_moment(self.tau1, self.tau2)

    @property
    def decay_time(self):
        return self.tau2


@dataclass(frozen=True, kw_only=True)
class LinAgrawal(RamanResponse):
    r"""Lin-Agrawal silica: :math:`h_R=(1-f_b)h_a+f_bh_b` with a Boson-peak term.

    :math:`\tilde H_b=(1-2i\Omega\tau_b)/(1-i\Omega\tau_b)^2` and :math:`h_a` the damped
    oscillator.
    """

    fraction: float = 0.245
    tau1: float = 12.2e-15
    tau2: float = 32e-15
    tau_b: float = 96e-15
    f_b: float = 0.21

    def __post_init__(self):
        for n in ("tau1", "tau2", "tau_b"):
            _positive(n, getattr(self, n))
        _as_float64(self, "fraction", "tau1", "tau2", "tau_b", "f_b")

    def __repr__(self) -> str:
        return (
            f"LinAgrawal(fraction={number(self.fraction)}, "
            f"tau1={quantity(self.tau1, 1e15, 'fs')}, "
            f"tau2={quantity(self.tau2, 1e15, 'fs')}, "
            f"tau_b={quantity(self.tau_b, 1e15, 'fs')}, f_b={number(self.f_b)})"
        )

    def transfer_function(self, grid: Grid) -> Array:
        w = jnp.asarray(grid.offset_omega)
        hb = (1.0 - 2j * w * self.tau_b) / (1.0 - 1j * w * self.tau_b) ** 2
        return (1.0 - self.f_b) * _damped(w, self.tau1, self.tau2) + self.f_b * hb

    @property
    def raman_time(self):
        # $\int t\,h_b\,\mathrm dt=0$, so only the oscillator term contributes.
        return self.fraction * (1.0 - self.f_b) * _damped_moment(self.tau1, self.tau2)

    @property
    def decay_time(self):
        return jnp.maximum(self.tau2, self.tau_b)


_C_CM = 29979245800.0  # speed of light in cm/s, to convert wavenumbers
_HC_CM = np.array(
    [
        56.25,
        100.0,
        231.25,
        362.5,
        463.0,
        497.0,
        611.5,
        691.67,
        793.67,
        835.5,
        930.0,
        1080.0,
        1215.0,
    ]
)
_HC_AMP = np.array(
    [1.0, 11.40, 36.67, 67.67, 74.0, 4.5, 6.8, 4.6, 4.2, 4.5, 2.7, 3.1, 3.0]
)
_HC_GAUSS = np.array(
    [
        52.10,
        110.42,
        175.00,
        162.50,
        135.33,
        24.5,
        41.5,
        155.00,
        59.5,
        64.3,
        150.0,
        91.0,
        160.0,
    ]
)
_HC_LORENTZ = np.array(
    [
        17.37,
        38.81,
        58.33,
        54.17,
        45.11,
        8.17,
        13.83,
        51.67,
        19.83,
        21.43,
        50.00,
        30.33,
        53.33,
    ]
)
_HC_W = 2 * np.pi * _C_CM * _HC_CM
_HC_G = np.pi * _C_CM * _HC_GAUSS
_HC_L = np.pi * _C_CM * _HC_LORENTZ


def _hc_raw(t: np.ndarray) -> np.ndarray:
    r"""Unnormalised 13-mode response at times :math:`t\ge0`."""
    t = np.asarray(t, dtype=float)[..., None]
    terms = _HC_AMP * np.exp(-_HC_L * t - _HC_G**2 * t**2 / 4.0) * np.sin(_HC_W * t)
    return terms.sum(axis=-1)


@functools.cache
def _hc_first_moment() -> float:
    r""":math:`\int t\,h_R\,\mathrm{d}t` for the normalised response.

    It is computed by a fine trapezoid.

    The step (0.1 fs) resolves the fastest mode (27 fs period) to
    :math:`\sim10^{-5}` and the window (10 ps) covers the Gaussian factor of every
    mode to :math:`e^{-30}`.
    """
    t = np.arange(0, 10e-12, 0.1e-15)
    h = _hc_raw(t)
    return float(np.trapezoid(t * h, t) / np.trapezoid(h, t))


def _sampled_transfer(h: Array, grid: Grid) -> Array:
    r"""Trapezoid-weighted transform of samples at :math:`t_n=n\Delta t`.

    The result is self-normalised.
    """
    n = grid.n_points
    w = jnp.ones(n).at[0].set(0.5)
    # $\Delta t\sum_n w_n h_n e^{+i\Omega_k t_n}$ is $N\Delta t\,\mathrm{ifft}(w h)$.
    raw = n * grid.dt * jnp.fft.ifft(w * h)
    return raw / raw[0]


@dataclass(frozen=True, kw_only=True)
class HollenbeckCantrell(RamanResponse):
    r"""The 13-mode intermediate-broadening silica response.

    Evaluated by the sampled path on the grid's :math:`\Delta t`. The default
    :math:`f_R=0.18` is Luna's choice (gnlse-python uses 0.2); the paper's own value
    is unconfirmed.
    """

    fraction: float = 0.18

    def __repr__(self) -> str:
        return (
            f"HollenbeckCantrell(fraction={number(self.fraction)}, 13 modes, "
            f"decay time {self.decay_time * 1e15:.6g} fs)"
        )

    def transfer_function(self, grid: Grid) -> Array:
        t = np.arange(grid.n_points) * grid.dt
        return _sampled_transfer(jnp.asarray(_hc_raw(t)), grid)

    @property
    def raman_time(self):
        return self.fraction * _hc_first_moment()

    @property
    def decay_time(self):
        return float(np.max(1.0 / _HC_L))


@dataclass(frozen=True, kw_only=True)
class SampledRaman(RamanResponse):
    r"""A user response :math:`h_R(n\Delta t)`, :math:`n=0\dots N-1`.

    Args:
        samples: The samples, length :math:`N` of the grid; self-normalised.
        dt: Sample spacing in s (static); must match ``grid.dt``.
        fraction: Raman fraction :math:`f_R`.
    """

    samples: Array
    dt: float

    def __post_init__(self):
        _as_float64(self, "fraction", "samples")
        object.__setattr__(self, "dt", float(self.dt))

    def __repr__(self) -> str:
        return (
            f"SampledRaman(fraction={number(self.fraction)}, "
            f"samples=shape {tuple(jnp.shape(self.samples))}, "
            f"dt={self.dt * 1e15:.6g} fs)"
        )

    def transfer_function(self, grid: Grid) -> Array:
        if abs(self.dt - grid.dt) > 1e-12 * grid.dt:
            raise ValueError(
                f"SampledRaman.dt={self.dt!r} does not match grid.dt={grid.dt!r}: "
                "resample the response on the grid's time step."
            )
        if jnp.shape(self.samples) != (grid.n_points,):
            raise ValueError(
                f"SampledRaman has {jnp.size(self.samples)} samples but the grid has "
                f"{grid.n_points} points: give one sample per grid point."
            )
        return _sampled_transfer(jnp.asarray(self.samples), grid)

    @property
    def raman_time(self):
        h = jnp.asarray(self.samples)
        t = jnp.arange(h.shape[0]) * self.dt
        w = jnp.ones(h.shape[0]).at[0].set(0.5)
        return self.fraction * jnp.sum(t * h) / jnp.sum(w * h)

    @property
    def decay_time(self):
        return None


register_fields(DampedOscillator, ("fraction", "tau1", "tau2"))
register_fields(LinAgrawal, ("fraction", "tau1", "tau2", "tau_b", "f_b"))
register_fields(HollenbeckCantrell, ("fraction",))
register_fields(SampledRaman, ("fraction", "samples"))


def check_raman_window(response: RamanResponse, grid: Grid) -> None:
    r"""Warn when :math:`T_w<10\,\tau_\mathrm{decay}` (wrap-around :math:`>e^{-10}`).

    Skipped when the decay time is unknown or traced.
    """
    tau = response.decay_time
    if tau is None or isinstance(tau, Tracer):
        return
    tau = float(tau)
    if grid.time_window < 10.0 * tau:
        warnings.warn(
            f"time window {grid.time_window * 1e12:.4g} ps is shorter than 10 Raman "
            f"decay times ({10 * tau * 1e12:.4g} ps): the response wraps around the "
            "periodic window; enlarge time_window.",
            RamanWindowWarning,
            stacklevel=2,
        )
