r"""Read gfem's mode-solver results (numpy and jax only; gfem is never imported).

gfem's mode travels as
:math:`e^{-\gamma s}e^{+i\omega t}=e^{-\alpha_f s}e^{i(\omega t-\beta s)}` with
:math:`\gamma=\alpha_f+i\beta` (1/m); kerrax's as :math:`e^{i(\beta z-\omega
t)}e^{-\alpha_f z}`. The same real :math:`\beta` and field attenuation :math:`\alpha_f`
therefore give :math:`\beta=\mathrm{Im}\,\gamma^\mathrm{gfem}`, the power attenuation
:math:`\alpha=2\,\mathrm{Re}\,\gamma^\mathrm{gfem}` and the dispersion coefficients
:math:`\beta_k=\mathrm{Re}\,\beta_k^\mathrm{gfem}`; the nonlinear coefficient, already
in :math:`e^{-i\omega t}`, is copied. Frequencies are static (they fix the row order
and the carrier row); values may be traced and only meet ``jnp`` operations and
static gathers, so a gradient flows from gfem's arrays to the outputs.
"""

import math

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer

# Relative tolerance for the carrier to count as a row of the grid: far above
# the rounding of c/lambda computed two ways (about 1e-16) and far below any
# spacing of a mode-solver grid.
_ROW_RTOL = 1e-9


def _static_frequency(name: str, value) -> np.ndarray:
    if isinstance(value, Tracer):
        raise TypeError(
            f"{name} is traced: the row frequencies are static. Close over the "
            "gfem result, or pass its frequency as a NumPy array."
        )
    f = np.asarray(value, dtype=np.float64)
    if f.ndim != 1:
        raise ValueError(
            f"{name} must be 1-D (one mode's rows), got shape {f.shape}; slice a batch."
        )
    if not (np.all(np.isfinite(f)) and np.all(f > 0)):
        raise ValueError(f"{name} must be finite and positive (Hz).")
    if np.unique(f).size != f.size:
        raise ValueError(f"{name} has repeated rows: drop the duplicates.")
    return f


def _rows(name: str, value, n: int) -> Array:
    arr = value if isinstance(value, Tracer) else jnp.asarray(value)
    if arr.shape != (n,):
        raise ValueError(
            f"{name} must have shape ({n},) like frequency, got {arr.shape}; "
            "slice a batch to one mode."
        )
    return arr


def gfem_parameters_from_arrays(
    frequency,
    propagation_constant,
    gamma_nl=None,
    *,
    carrier_frequency: float,
    beta_2=None,
    beta_3=None,
) -> dict:
    r"""Convert gfem's per-row arrays to kerrax's conventions.

    Args:
        frequency: Row frequencies in Hz (static, any order), shape ``(n,)``.
        propagation_constant: gfem's complex :math:`\gamma=\alpha_f+i\beta` in 1/m
            (``PortModeResult.gamma``), shape ``(n,)``. Not the nonlinear
            coefficient.
        gamma_nl: gfem's complex :math:`\gamma_\mathrm{NL}` in 1/(W m)
            (``KerrNonlinearity.gamma_nl``), shape ``(n,)``, or ``None``. For
            a 2D line port it is in 1/W and :math:`|A|^2` is read as W/m; only the
            product :math:`\gamma|A|^2` in 1/m matters.
        carrier_frequency: Hz; must equal a row to :math:`10^{-9}` relative.
        beta_2: gfem's complex :math:`\beta_2` in :math:`\mathrm{s}^2`/m, or ``None``.
        beta_3: gfem's complex :math:`\beta_3` in :math:`\mathrm{s}^3`/m, or ``None``.

    Returns:
        A dict with ``carrier_frequency`` (float, the row's value),
        ``nonlinear_coefficient`` (0-d complex or ``None``),
        ``dispersion_coefficients`` (:math:`(\beta_2,\beta_3)` real at the carrier row,
        ``(1,)`` without ``beta_3``, ``None`` without ``beta_2``),
        ``carrier_alpha`` (0-d, 1/m), and over the rows sorted ascending
        ``angular_frequency`` (static NumPy, rad/s), ``phase_constant``
        (rad/m) and ``alpha`` (power, 1/m).

    Raises:
        TypeError: a traced frequency.
        ValueError: bad shapes or frequencies, ``beta_3`` without ``beta_2``,
            or a carrier that is not a row.
    """
    f = _static_frequency("frequency", frequency)
    n = f.size
    gam = _rows("propagation_constant", propagation_constant, n)
    order = np.argsort(f, kind="stable")  # static permutation
    fs = f[order]
    fc = float(carrier_frequency)
    nearest = int(np.argmin(np.abs(fs - fc)))
    if abs(fs[nearest] - fc) > _ROW_RTOL * fc:
        lo = fs[max(np.searchsorted(fs, fc) - 1, 0)]
        hi = fs[min(np.searchsorted(fs, fc), n - 1)]
        raise ValueError(
            f"carrier_frequency {fc:.12g} Hz is not a row of the gfem grid (nearest "
            f"rows {lo:.12g} and {hi:.12g} Hz): gfem's beta_2, beta_3 and gamma_nl "
            "are exact only on rows. Add the carrier to the PortMode frequencies."
        )
    if beta_3 is not None and beta_2 is None:
        raise ValueError("beta_3 was given without beta_2.")
    gam_s = gam[order]
    out: dict = {
        "carrier_frequency": float(fs[nearest]),
        "angular_frequency": 2.0 * math.pi * fs,
        "phase_constant": jnp.imag(gam_s),
        "alpha": 2.0 * jnp.real(gam_s),
        "carrier_alpha": 2.0 * jnp.real(gam_s[nearest]),
        "nonlinear_coefficient": None,
        "dispersion_coefficients": None,
    }
    if gamma_nl is not None:
        out["nonlinear_coefficient"] = _rows("gamma_nl", gamma_nl, n)[order][nearest]
    if beta_2 is not None:
        ks = [_rows("beta_2", beta_2, n)]
        if beta_3 is not None:
            ks.append(_rows("beta_3", beta_3, n))
        out["dispersion_coefficients"] = jnp.stack(
            [jnp.real(k[order][nearest]) for k in ks]
        )
    return out


def _attr(obj, name: str, produced_by: str):
    try:
        return getattr(obj, name)
    except AttributeError:
        msg = (
            f"the object has no attribute {name!r}; expected a gfem result "
            f"from {produced_by}."
        )
        raise TypeError(msg) from None


def gfem_parameters(mode, kerr=None, *, carrier_frequency: float) -> dict:
    r"""Read a gfem port-mode result (and Kerr coefficients) by attribute name.

    Reads ``mode.frequency``, ``.gamma``, ``.beta_2``, ``.beta_3``, ``.port``,
    ``.mode`` and, if ``kerr`` is given, ``kerr.frequency``, ``.gamma_nl``,
    ``.port``, ``.mode``; checks that they belong together and calls
    :func:`gfem_parameters_from_arrays`. A ``mode.beta_2`` of ``None`` (a
    driven result's port mode) gives ``dispersion_coefficients=None``.

    Raises:
        TypeError: a missing attribute, or a traced frequency.
        ValueError: ``kerr`` computed for other rows or another port or mode,
            plus the errors of :func:`gfem_parameters_from_arrays`.
    """
    src_mode = "gfem.PortMode(...).solve"
    src_kerr = "gfem.kerr_nonlinearity"
    m_freq = _attr(mode, "frequency", src_mode)
    gamma = _attr(mode, "gamma", src_mode)
    beta_2 = _attr(mode, "beta_2", src_mode)
    beta_3 = _attr(mode, "beta_3", src_mode) if beta_2 is not None else None
    gamma_nl = None
    freq = m_freq
    if kerr is not None:
        k_freq = _attr(kerr, "frequency", src_kerr)
        gamma_nl = _attr(kerr, "gamma_nl", src_kerr)
        for name in ("port", "mode"):
            a, b = _attr(mode, name, src_mode), _attr(kerr, name, src_kerr)
            if not (a is b or bool(np.all(a == b))):
                raise ValueError(
                    f"kerr.{name} ({b!r}) differs from mode.{name} ({a!r}): "
                    "compute the Kerr coefficients from this mode."
                )
        kf = _static_frequency("kerr.frequency", k_freq)
        mf = _static_frequency("mode.frequency", m_freq)
        if kf.shape != mf.shape or not np.allclose(kf, mf, rtol=1e-12, atol=0.0):
            raise ValueError(
                "kerr.frequency differs from mode.frequency: compute the Kerr "
                "coefficients from this mode."
            )
        freq = k_freq
    return gfem_parameters_from_arrays(
        freq,
        gamma,
        gamma_nl,
        carrier_frequency=carrier_frequency,
        beta_2=beta_2,
        beta_3=beta_3,
    )
