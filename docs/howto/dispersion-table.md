# Tabulated dispersion

<!-- type: how-to -->

How do I propagate with a measured or simulated phase constant $\beta(\omega)$
instead of Taylor coefficients? Wrap the samples in {py:obj}`kerrax.Tabulated`
and give that to the waveguide as its `dispersion`. The table holds the
absolute phase constant $\beta$ in 1/m against absolute angular frequency in
rad/s; kerrax removes $\beta_0$ and the group delay $\beta_1\Omega$ at the
carrier itself, so the frame and the carrier phase are right whatever offset
the samples carry.

```python
import math

import jax.numpy as jnp
import numpy as np
from scipy.constants import c

import kerrax as kx

grid = kx.Grid(n_points=2**10, time_window=5e-12, carrier_wavelength=835e-9)
betas = jnp.array([-11.830e-27, 8.1038e-41, -9.5205e-56])  # beta_2.. in s^k/m

# Stand-in for your data: 49 samples of beta(omega), here a Taylor series about
# the carrier plus a group index of 1.5 and an arbitrary beta_0.
omega = grid.omega0 + 2 * math.pi * np.linspace(-120e12, 120e12, 49)  # rad/s
offset = omega - grid.omega0
beta = 5.0e6 + 1.5 * offset / c
for k, b in enumerate(betas):
    beta = beta + b * offset ** (k + 2) / math.factorial(k + 2)

table = kx.Tabulated(omega, beta)
fiber = kx.Waveguide(
    dispersion=table, gamma=0.11, carrier_frequency=grid.carrier_frequency
)
print(table)
```

```text
Tabulated(49 samples, band=239.033 THz to 479.033 THz, real values)
```

`Tabulated.from_wavelength(wavelength, values)` takes the samples on vacuum
wavelengths in m instead, in any order. The samples need not be evenly spaced;
at least four are required, and the frequencies are static (they fix the
spline), while the values carry gradients.

The propagation is the same call as with Taylor coefficients. Here the table
reproduces the Taylor run it was built from:

```python
pulse = kx.sech_pulse(grid, peak_power=10e3, t0=28.4e-15)
taylor = kx.Waveguide(
    dispersion=betas, gamma=0.11, carrier_frequency=grid.carrier_frequency
)
z = jnp.array([0.0, 0.02])  # m
run_table = kx.propagate(pulse, fiber, grid, z=z)
run_taylor = kx.propagate(pulse, taylor, grid, z=z)
esd = run_table.energy_spectral_density[-1]  # J/Hz
difference = jnp.max(jnp.abs(esd - run_taylor.energy_spectral_density[-1]))
print(f"spectra differ by {float(difference / jnp.max(esd)):.1e} of the peak")
print("energy outside the band:", run_table.energy_outside_band)
```

```text
spectra differ by 5.3e-06 of the peak
energy outside the band: [0. 0.]
```

## Limits

- Inside the band the interpolant is a not-a-knot cubic spline. A linear
  interpolant is not offered, because its second derivative, $\beta_2$, would
  vanish.
- Outside the band $\beta$ continues linearly with the edge slope, so no
  dispersion is invented where nothing is known. A power attenuation
  $\alpha(\omega)$ given as a table is held constant instead, so that a slope
  cannot turn loss into gain.
- A band narrower than the spectrum is not an error. `energy_outside_band` is
  the fraction of the energy at frequencies the table does not cover, per
  snapshot; keep it near zero, which for a supercontinuum means a table that
  spans the whole spectrum.
- The spline's second derivative has the accuracy of the samples: noise in
  measured $\beta$ becomes much larger noise in $\beta_2$. Smooth or fit the
  data first when it comes from a measurement.
- When the waveguide sets `carrier_frequency`, a grid with another carrier
  (beyond $10^{-9}$ relative) is refused.
- The same wrapper tabulates the attenuation (`alpha=`) and, read at the
  carrier only, the nonlinear coefficient (`gamma=`).

Next: [Waveguides from gfem](from-gfem.md) builds such tables from a mode
solver, and [Conventions](../conventions.md) fixes the sign of $\beta_2$.
