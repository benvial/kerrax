r"""The nonlinear operator of the GNLSE on plain arrays.

Internal FFT convention (the one the steppers use). The state is the spectrum
:math:`\tilde A_k=\mathrm{ifft}(A)_k` in natural FFT order, so that
:math:`A=\mathrm{fft}(\tilde A)`: the transform from time to offset frequency has the
kernel :math:`e^{+i\Omega T}`, matching the :math:`e^{-i\omega t}` field convention.
There is no :math:`N\Delta t` scale factor and no centring phase: those belong to
:meth:`kerrax.Grid.to_spectrum`, which is for users. The operator is
shift-invariant in :math:`T`, so the two conventions differ only by a constant
factor and a phase on the spectrum, and the result returned here is in the
same internal convention as the input.

The operator is

.. math::

    \hat N=i\max(1+\tau_\mathrm{shock}\Omega,0)\,\mathcal
    F\{A[((1-f_R)\mathrm{Re}\,\gamma
    +i\,\mathrm{Im}\,\gamma)|A|^2+f_R\,\mathrm{Re}\,\gamma\,(h_R*|A|^2)]\}.

The shock factor is clipped at zero: where :math:`\omega_0+\Omega\le0` it has no
physical meaning, and unclipped those bins grow from round-off.
"""

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike


def _squared_modulus(a: ArrayLike) -> Array:
    r"""The squared modulus :math:`(\mathrm{Re}\,a)^2+(\mathrm{Im}\,a)^2`.

    Not ``abs(a) ** 2``: the derivative of :math:`|a|` at :math:`a=0` is
    undefined, so a second derivative through ``abs`` is NaN wherever the field
    is exactly zero, while this sum of squares has the exact derivative
    :math:`2a` there. The value agrees to round-off.
    """
    a = jnp.asarray(a)
    return a.real**2 + a.imag**2


def shock_factor(tau_shock: ArrayLike, offset_omega: ArrayLike) -> Array:
    r"""The clipped self-steepening factor.

    It is :math:`\max(1+\tau_\mathrm{shock}\Omega,0)`.
    """
    return jnp.maximum(1.0 + tau_shock * jnp.asarray(offset_omega), 0.0)


def nonlinear_operator(
    spectrum: ArrayLike,
    *,
    gamma: ArrayLike,
    fraction: ArrayLike | None,
    raman_transfer: ArrayLike | None,
    tau_shock: ArrayLike,
    offset_omega: ArrayLike,
) -> Array:
    r"""The nonlinear term :math:`\hat N` of a spectrum (internal FFT convention).

    Args:
        spectrum: :math:`\tilde A=\mathrm{ifft}(A)`, natural FFT order, last axis.
        gamma: Complex nonlinear coefficient :math:`\gamma` in 1/(W m).
        fraction: Raman fraction :math:`f_R`, applied to :math:`\mathrm{Re}\,\gamma`
            only.
        raman_transfer: :math:`\tilde H_R(\Omega_k)` in the same order, with
            :math:`\tilde H_R(0)=1`, or ``None`` for no Raman response (the
            convolution is then skipped and ``fraction`` is ignored).
        tau_shock: Shock time in s; 0 switches self-steepening off.
        offset_omega: Offset angular frequency :math:`\Omega_k` in rad/s.

    Returns:
        :math:`\hat N` as a spectrum in the same convention.
    """
    s = jnp.asarray(spectrum, dtype=jnp.complex128)
    gamma = jnp.asarray(gamma, dtype=jnp.complex128)
    re_g = gamma.real
    a = jnp.fft.fft(s, axis=-1)
    p = _squared_modulus(a)
    if raman_transfer is None:
        nl = a * (gamma * p)
    else:
        fraction = jnp.asarray(fraction)
        # $h_R*|A|^2$ is real, but the closed-form $\tilde H_R$ is not Hermitian
        # at the Nyquist bin, so the transform carries an imaginary part of
        # about $10^{-14}$ there that would break the symmetry of the scheme.
        conv = jnp.fft.fft(raman_transfer * jnp.fft.ifft(p, axis=-1), axis=-1).real
        g_e = (1.0 - fraction) * re_g + 1j * gamma.imag
        nl = a * (g_e * p + fraction * re_g * conv)
    return 1j * shock_factor(tau_shock, offset_omega) * jnp.fft.ifft(nl, axis=-1)
