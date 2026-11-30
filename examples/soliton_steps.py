r"""Soliton steps in a detuning scan from vacuum noise.

The experiment's route to a soliton comb: start from vacuum noise and sweep the
laser from blue to red across the resonance of the ring of `soliton_comb.py`,
the normalised detuning $\zeta_0$ going from $-2$ to $7$ in 300 photon lifetimes
at $f^2=6$. The field passes through modulation instability and chaos, and
settles into a number of solitons, each of which makes the transmission step up
as it is lost. How many remain depends on the noise: the script prints the
count for one key and does not polish the field with Newton's method, because
chaos amplifies round-off (the count is not portable across platforms) and
Newton stalls on a field with several solitons.
"""

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
from soliton_comb import F2, N_MODES, docs_ring

import kerrax as kx

LIFETIMES = 300  # duration of the scan, in photon lifetimes 1 / kappa


def count_solitons(power: np.ndarray, floor: float = 2.0) -> int:
    """The number of pulses of the intracavity power, on the periodic window.

    A pulse is a local maximum above ``floor`` times the mean power, so the
    flat background and weak ripples do not count.
    """
    above = power > floor * power.mean()
    peak = (power >= np.roll(power, 1)) & (power > np.roll(power, -1))
    return int(np.sum(above & peak))


def main() -> None:
    """Run the example and print its results."""
    start = time.perf_counter()
    ring = docs_ring()
    grid = ring.grid(N_MODES)
    pump = kx.Pump.from_normalised(
        ring, grid, normalised_pump=math.sqrt(F2), normalised_detuning=0.0
    )
    kappa = float(ring.coupled_mode_parameters(grid).linewidth)  # rad/s
    # The photon lifetime is 1 / kappa. One snapshot per lifetime keeps each
    # segment well inside the step budget (about 10 to 140 steps per lifetime,
    # against the default max_steps of 4096 per segment).
    duration = LIFETIMES / kappa  # s
    scan = kx.DetuningScan(
        t=jnp.array([0.0, duration]),
        detuning=jnp.array([-kappa, 3.5 * kappa]),  # zeta_0 = 2 detuning / kappa
    )
    run = kx.evolve(
        kx.vacuum_noise(ring, grid, key=jax.random.key(0)),
        ring,
        grid,
        pump=kx.Pump(power=pump.power, detuning=scan),
        t=jnp.linspace(0.0, duration, LIFETIMES + 1),
    )
    zeta0 = 2 * np.asarray(run.detuning) / kappa
    transmission = np.asarray(run.transmission)
    print(f"steps: {int(run.n_steps)}, success {bool(run.success)}")
    for z in (-2.0, 0.0, 2.0, 4.0, 6.0, 7.0):
        k = int(np.argmin(np.abs(zeta0 - z)))
        print(f"zeta_0 {zeta0[k]:+.2f}: transmission {transmission[k]:.4f}")

    # soliton steps: the largest jumps of the transmission between snapshots
    jumps = np.diff(transmission)
    for k in np.argsort(jumps)[::-1][:3]:
        print(
            f"step of {jumps[k]:+.4f} in transmission at zeta_0 "
            f"{zeta0[k]:+.2f} to {zeta0[k + 1]:+.2f}"
        )
    power = np.abs(np.asarray(run.field[-1])) ** 2
    print(f"solitons left at zeta_0 = {zeta0[-1]:.1f}: {count_solitons(power)}")
    print(f"wall time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
