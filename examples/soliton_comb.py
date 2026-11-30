r"""The single dissipative Kerr soliton of a microring and its existence range.

A critically coupled silicon-nitride ring of radius 100 um (group index 2.1,
$\beta_2=-60$ ps$^2$/km, $\gamma=1$ /(W m), intrinsic quality factor
$2\times10^6$) is pumped at 1550 nm with the normalised pump $f^2=6$ and the
normalised detuning $\zeta_0=4$. Newton's method finds the stationary
soliton from the sech ansatz; the script prints its comb and transmission.
Continuation then follows it to larger detuning until it ceases to exist, to be
compared with the existence bound $\zeta_0\le\pi^2f^2/8$ of the soliton on a
flat background.
"""

import math
import time

import jax.numpy as jnp
import numpy as np
from scipy.constants import c

import kerrax as kx

WAVELENGTH = 1550e-9  # m, the pumped resonance
GROUP_INDEX = 2.1
RADIUS = 100e-6  # m
QUALITY_FACTOR = 2e6  # intrinsic
F2 = 6.0  # normalised pump squared
ZETA0 = 4.0  # normalised detuning
N_MODES = 512


def docs_ring() -> kx.Resonator:
    """The critically coupled ring of the documentation."""
    length = 2 * math.pi * RADIUS
    # intrinsic power loss in 1/m from the quality factor: kappa_0 = omega_0 / Q_i
    alpha = 2 * math.pi * GROUP_INDEX / (WAVELENGTH * QUALITY_FACTOR)
    waveguide = kx.Waveguide(
        dispersion=jnp.array([-60e-27]),  # beta_2 in s^2/m, anomalous
        gamma=1.0,  # 1/(W m)
        alpha=alpha,
        carrier_frequency=c / WAVELENGTH,
    )
    return kx.Resonator(
        waveguide=waveguide,
        length=length,
        coupling=alpha * length,  # critical coupling
        group_index=GROUP_INDEX,
    )


def main() -> None:
    """Run the example and print its results."""
    start = time.perf_counter()
    ring = docs_ring()
    grid = ring.grid(N_MODES)
    pump = kx.Pump.from_normalised(
        ring, grid, normalised_pump=math.sqrt(F2), normalised_detuning=ZETA0
    )
    print(ring)
    print(f"pump: {pump}")
    state = kx.steady_state(kx.soliton_ansatz(ring, grid, pump), ring, grid, pump=pump)

    lines = np.asarray(state.mode_power)  # W per resonance, intracavity
    line_db = 10 * np.log10(np.maximum(lines, 1e-300) / lines.max())
    free_spectral_range = float(ring.coupled_mode_parameters(grid).free_spectral_range)
    print(
        f"soliton: {int(state.iterations)} Newton iterations, "
        f"residual {float(state.residual):.1e}, success {bool(state.success)}"
    )
    print(f"transmission: {float(state.transmission):.4f}")
    print(
        "repetition rate minus free spectral range: "
        f"{float(state.repetition_rate) - free_spectral_range:+.3e} Hz"
    )
    print(f"comb lines within 30 dB of the strongest: {int(np.sum(line_db > -30))}")
    print(f"strongest intracavity line: {lines.max() * 1e3:.1f} mW")
    print(f"converted power: {float(np.sum(state.comb_power[1:])) * 1e3:.2f} mW")

    # The existence range: each solve starts from the previous soliton. The
    # first failure is reported, not raised, so the loop ends there.
    options = kx.SteadyStateOptions(throw=False)
    previous = state
    last = ZETA0
    for zeta0 in np.arange(ZETA0 + 0.25, 9.0, 0.25):
        p = kx.Pump.from_normalised(
            ring,
            grid,
            normalised_pump=math.sqrt(F2),
            normalised_detuning=float(zeta0),
        )
        candidate = kx.steady_state(previous, ring, grid, pump=p, options=options)
        if not bool(candidate.success):
            break
        previous, last = candidate, float(zeta0)
    print(
        f"last converged detuning zeta_0: {last:.2f}; "
        f"existence bound pi^2 f^2 / 8 = {math.pi**2 * F2 / 8:.3f}"
    )
    print(f"wall time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
