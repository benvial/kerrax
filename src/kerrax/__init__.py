"""kerrax: differentiable GNLSE and LLE propagation in JAX.

Importing kerrax switches JAX to double precision (``jax_enable_x64``) for the
whole process, before any kerrax array exists: spectra of a supercontinuum span
more than 100 dB, which single precision cannot hold, and SI dispersion
coefficients underflow in float32. See :mod:`kerrax.conventions`.
"""

import jax

jax.config.update("jax_enable_x64", True)  # must precede every submodule import

from importlib.metadata import PackageNotFoundError, version  # noqa: E402

from kerrax import conventions  # noqa: E402
from kerrax._coupled_mode import CoupledModeParameters  # noqa: E402
from kerrax._evolve import EvolutionResult, evolve  # noqa: E402
from kerrax._grid import Grid  # noqa: E402
from kerrax._propagate import (  # noqa: E402
    PropagationResult,
    SolverOptions,
    StepSchedule,
    propagate,
)
from kerrax._pulses import gaussian_pulse, sech_pulse  # noqa: E402
from kerrax._raman import (  # noqa: E402
    DampedOscillator,
    HollenbeckCantrell,
    LinAgrawal,
    RamanResponse,
    SampledRaman,
)
from kerrax._resonator import (  # noqa: E402
    DetuningScan,
    Pump,
    Resonator,
    homogeneous_state,
    vacuum_noise,
)
from kerrax._solitons import (  # noqa: E402
    dispersion_length,
    nonlinear_length,
    soliton_order,
    soliton_peak_power,
    soliton_period,
)
from kerrax._steady import (  # noqa: E402
    SteadyState,
    SteadyStateOptions,
    soliton_ansatz,
    steady_state,
)
from kerrax._tabulated import Tabulated  # noqa: E402
from kerrax._waveguide import Waveguide, alpha_from_db  # noqa: E402
from kerrax.errors import PropagationError, RamanWindowWarning, SteadyStateError  # noqa: E402

try:
    __version__ = version("kerrax")
except PackageNotFoundError:  # pragma: no cover - source tree without install
    __version__ = "0+unknown"

__all__ = [
    "CoupledModeParameters",
    "DampedOscillator",
    "DetuningScan",
    "EvolutionResult",
    "Grid",
    "HollenbeckCantrell",
    "LinAgrawal",
    "PropagationError",
    "PropagationResult",
    "Pump",
    "RamanResponse",
    "RamanWindowWarning",
    "Resonator",
    "SampledRaman",
    "SolverOptions",
    "SteadyState",
    "SteadyStateError",
    "SteadyStateOptions",
    "StepSchedule",
    "Tabulated",
    "Waveguide",
    "__version__",
    "alpha_from_db",
    "conventions",
    "dispersion_length",
    "evolve",
    "gaussian_pulse",
    "homogeneous_state",
    "nonlinear_length",
    "propagate",
    "sech_pulse",
    "soliton_ansatz",
    "soliton_order",
    "soliton_peak_power",
    "soliton_period",
    "steady_state",
    "vacuum_noise",
]
