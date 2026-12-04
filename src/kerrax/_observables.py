r"""Line observables of an intracavity field, shared by every resonator result.

The field is :math:`E` in :math:`\sqrt{\mathrm W}` on the grid, :math:`\tilde
E=\mathrm{ifft}(E)` is its spectrum on the resonances, and the through port is
:math:`E_\mathrm{out}=\sqrt P-\sqrt\theta\,E`. Every property broadcasts over leading
axes of ``field`` (a time series of snapshots, a batch).
"""

import jax.numpy as jnp
import numpy as np
from jax import Array

from kerrax._nonlinear import _squared_modulus


def _mode_indices(n: int) -> np.ndarray:
    r"""The signed FFT bins :math:`0,1,\dots,-2,-1` of an :math:`N`-point grid."""
    return np.concatenate([np.arange(0, (n - 1) // 2 + 1), np.arange(-(n // 2), 0)])


class LineObservables:
    r"""Mixin: mode power, through port and transmission of ``field``.

    The host provides ``field`` (``(..., N)``), ``grid``, ``resonator`` and
    ``pump``.
    """

    @property
    def mode_index(self) -> Array:
        r"""The signed mode index :math:`\mu` of each spectral bin, shape ``(N,)``."""
        return jnp.asarray(_mode_indices(self.grid.n_points))  # ty: ignore[unresolved-attribute]

    @property
    def mode_power(self) -> Array:
        r"""The intracavity power :math:`|\tilde E_\mu|^2` in W per resonance."""
        return _squared_modulus(jnp.fft.ifft(self.field, axis=-1))  # ty: ignore[unresolved-attribute]

    @property
    def intracavity_power(self) -> Array:
        r"""The mean power :math:`\langle|E|^2\rangle=\sum_\mu|\tilde E_\mu|^2` in W."""
        return jnp.mean(_squared_modulus(self.field), axis=-1)  # ty: ignore[unresolved-attribute]

    @property
    def through_port(self) -> Array:
        r"""The bus output field :math:`\sqrt P-\sqrt\theta\,E`.

        Its unit is :math:`\sqrt{\mathrm{W}}`.
        """
        theta = jnp.asarray(self.resonator.coupling)[..., None]  # ty: ignore[unresolved-attribute]
        power = jnp.asarray(self.pump.power)[..., None]  # ty: ignore[unresolved-attribute]
        return jnp.sqrt(power) - jnp.sqrt(theta) * self.field  # ty: ignore[unresolved-attribute]

    @property
    def transmission(self) -> Array:
        r"""The through-port transmission :math:`\langle|E_\mathrm{out}|^2\rangle/P`."""
        power = jnp.asarray(self.pump.power)  # ty: ignore[unresolved-attribute]
        return jnp.mean(_squared_modulus(self.through_port), axis=-1) / power

    @property
    def comb_power(self) -> Array:
        r"""The line power :math:`|\sqrt P\delta_{\mu0}-\sqrt\theta\tilde E_\mu|^2`.

        Its unit is W.
        """
        return _squared_modulus(jnp.fft.ifft(self.through_port, axis=-1))
