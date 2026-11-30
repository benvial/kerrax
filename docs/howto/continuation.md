# Follow a soliton in detuning

<!-- type: how-to -->

How do I follow a dissipative Kerr soliton as the pump is tuned, and find where
it ceases to exist? Solve it once from the sech ansatz, then solve again at each
new detuning starting from the previous steady state (a continuation). With
`throw=False` the first solve that does not converge returns instead of
raising, and the loop stops there. The ring is the critically coupled 100 µm
silicon-nitride ring of the front page, on 256 modes:

```python
import math

import jax.numpy as jnp
from scipy.constants import c

import kerrax as kx

wavelength, group_index = 1550e-9, 2.1  # m, the pumped resonance
length = 2 * math.pi * 100e-6  # m
alpha = 2 * math.pi * group_index / (wavelength * 2e6)  # 1/m, intrinsic Q of 2e6
waveguide = kx.Waveguide(
    dispersion=jnp.array([-60e-27]),  # beta_2 in s^2/m, anomalous
    gamma=1.0,  # 1/(W m)
    alpha=alpha,
    carrier_frequency=c / wavelength,
)
ring = kx.Resonator(
    waveguide=waveguide, length=length, coupling=alpha * length, group_index=group_index
)
grid = ring.grid(256)
pump = kx.Pump.from_normalised(
    ring, grid, normalised_pump=math.sqrt(6.0), normalised_detuning=4.0
)
state = kx.steady_state(kx.soliton_ansatz(ring, grid, pump), ring, grid, pump=pump)
kappa = ring.coupled_mode_parameters(grid).linewidth  # rad/s

options, previous = kx.SteadyStateOptions(throw=False), state
path = {}  # zeta_0 -> converged state
for zeta0 in jnp.arange(4.25, 9.0, 0.25):  # zeta_0 = 2 detuning / kappa
    detuned = pump.replace(detuning=zeta0 * kappa / 2)  # rad/s
    candidate = kx.steady_state(previous, ring, grid, pump=detuned, options=options)
    if not candidate.success:
        print(f"no soliton found at zeta_0 = {float(zeta0):.2f}")
        break
    previous = path[float(zeta0)] = candidate
f2 = 6.0  # the normalised pump squared
print(
    f"last converged zeta_0 {max(path):.2f}; pi^2 f^2 / 8 = {math.pi**2 * f2 / 8:.2f}"
)
```

```text
no soliton found at zeta_0 = 7.50
last converged zeta_0 7.25; pi^2 f^2 / 8 = 7.40
```

The last converged detuning lies just below $\pi^2f^2/8$, the end of the
soliton's existence range for the normalised pump $f$ and normalised detuning
$\zeta_0=2(\omega_0-\omega_p)/\kappa$, and the first failure just above it.
Each state in `path` has the usual observables; the drift is the extra delay
per round trip as a fraction of the round-trip time (positive is slower):

```python
for zeta0 in (4.25, 5.75, 7.25):
    s = path[zeta0]
    print(
        f"zeta_0 {zeta0:.2f}: transmission {float(s.transmission):.4f}, "
        f"drift {float(s.drift):+.1e}"
    )
```

```text
zeta_0 4.25: transmission 0.9145, drift +3.1e-06
zeta_0 5.75: transmission 0.9394, drift +4.0e-06
zeta_0 7.25: transmission 0.9471, drift +4.9e-06
```

## Limits

- The loop is a walk, not a guarantee: a step that is too long can land
  outside Newton's basin, and the loop then stops short of the true end. Halve
  the step near a failure to bracket the end more tightly.
- A failed state holds the last finite iterate and its derivative is NaN, so
  check `success` before using or differentiating a state.
- A converged state is a stationary one. Whether it is reached from a laser
  scan, and how many solitons survive, is a time-domain question
  ([Soliton steps in a scan](../tutorials/soliton-steps.ipynb)).
- Each solve uses the previous field as its guess and as the pinning template
  that holds the soliton in place in fast time. The guess carries no gradient:
  the derivative of a state with respect to the ring or the pump is implicit in
  that solve alone, whatever path led to it.
- Newton's method is local: it finds the steady state near its guess, so a
  different soliton branch needs its own starting field. The method and its
  pinning are in the [steady-state theory](../theory/steady-state.md).
