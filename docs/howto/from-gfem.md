# Waveguides from gfem

<!-- type: how-to -->

How do I turn the result of a [gfem](https://github.com/benvial/gfem) mode
solve into a kerrax waveguide or ring? With a gfem port-mode result `mode` and
its Kerr coefficients `kerr`, one call converts everything to kerrax's
conventions. kerrax never imports gfem, so this call is the only place the two
meet; it is shown here but not run, because gfem is not a dependency:

```{code-block} python
fiber = kx.Waveguide.from_gfem(
    mode, kerr, carrier_frequency=c / 1550e-9, dispersion="table"
)
```

`dispersion="table"` keeps $\beta(\omega)$ and $\alpha(\omega)$ over gfem's whole
band as {py:obj}`kerrax.Tabulated`; `"taylor"` keeps $\beta_2,\beta_3$ and the
loss at the carrier row. The carrier must be one of the solved frequencies.

## Without gfem installed

`Waveguide.from_gfem_arrays` takes the same numbers as plain arrays, and the
repository's `tests/data/gfem_strip.npz` holds a real result: a silicon strip,
500 nm by 220 nm in silica, fundamental TE-like mode, 31 rows from 1.40 to
1.70 µm. The two routes at 1550 nm:

```python
import math

import jax.numpy as jnp
import numpy as np
from scipy.constants import c

import kerrax as kx

rows = np.load("tests/data/gfem_strip.npz")
frequency = rows["frequency"]  # Hz, descending as gfem stored it
carrier = float(frequency[np.argmin(np.abs(frequency - c / 1550e-9))])  # a row
common = dict(
    carrier_frequency=carrier,
    gamma_nl=rows["gamma_nl"],  # 1/(W m)
)
table = kx.Waveguide.from_gfem_arrays(
    frequency, rows["gamma"], dispersion="table", **common
)
taylor = kx.Waveguide.from_gfem_arrays(
    frequency,
    rows["gamma"],
    dispersion="taylor",
    beta_2=rows["beta_2"],
    beta_3=rows["beta_3"],
    **common,
)
beta_2_table = float(table.dispersion.derivative(2 * math.pi * carrier, 2))
print(f"beta_2 from gfem   {float(taylor.dispersion[0]) * 1e27:.1f} ps^2/km")
print(f"beta_2 from table  {beta_2_table * 1e27:.1f} ps^2/km")
print(f"gamma              {complex(taylor.gamma):.1f} 1/(W m)")
```

```text
beta_2 from gfem   -1819.6 ps^2/km
beta_2 from table  -1819.9 ps^2/km
gamma              176.7+43.6j 1/(W m)
```

The table is a spline of $\beta(\omega)$, so its second derivative reproduces
gfem's own $\beta_2$ to $2\times10^{-4}$ relative, here. A grid for the table
route must fit inside gfem's band: the strip's table covers 176 to 214 THz, so
a window of 4 ps with 128 points (a bandwidth of $\pm16$ THz) is inside it.

```python
grid = kx.Grid.from_frequency(128, 4e-12, carrier)
pulse = kx.sech_pulse(grid, peak_power=0.5, t0=100e-15)
run = kx.propagate(pulse, table, grid, z=jnp.array([0.0, 1e-3]))
print(f"energy kept after 1 mm: {float(run.energy[-1] / run.energy[0]):.4f}")
print("energy outside the table band:", run.energy_outside_band)
```

```text
energy kept after 1 mm: 0.9720
energy outside the table band: [0. 0.]
```

The energy lost is the two-photon loss of the complex $\gamma_\mathrm{NL}$,
copied unchanged ([Two-photon absorption](two-photon-absorption.md)).

## A ring from a bent mode

`tests/data/gfem_ring_bent.npz` is gfem's bent silicon strip at a reference
radius $R=10$ µm. Its values are per unit length of the reference arc, so the
round-trip length is $2\pi R$. That gfem result is lossless, so the loss is
set from an intrinsic quality factor, and the coupling for critical coupling,
$\theta=\alpha L$:

```python
bent = np.load("tests/data/gfem_ring_bent.npz")
frequency = bent["frequency"]
carrier = float(frequency[np.argmin(np.abs(frequency - c / 1550e-9))])
waveguide = kx.Waveguide.from_gfem_arrays(
    frequency,
    bent["gamma"],
    bent["gamma_nl"],
    carrier_frequency=carrier,
    dispersion="table",
)
index = bent["n_g"][np.argmin(np.abs(frequency - carrier))].real  # group index
length = 2 * math.pi * float(bent["bend_radius"])  # m
alpha = 2 * math.pi * carrier * index / (c * 1e5)  # 1/m, intrinsic Q of 1e5
ring = kx.Resonator(
    waveguide=waveguide.replace(alpha=alpha), length=length, coupling=alpha * length
)
numbers = ring.coupled_mode_parameters(ring.grid(8))
print(f"FSR       {float(numbers.free_spectral_range) * 1e-9:.1f} GHz")
print(f"D_2/2pi   {float(numbers.d2) / (2 * math.pi) * 1e-6:.1f} MHz")
print(f"threshold {float(numbers.threshold_power) * 1e3:.2f} mW")
```

```text
FSR       1136.9 GHz
D_2/2pi   341.3 MHz
threshold 10.27 mW
```

## Limits

- The conversion is one operation per number: $\beta=\mathrm{Im}\,\gamma$,
  $\alpha=2\,\mathrm{Re}\,\gamma$ (power), $\beta_k=\mathrm{Re}\,\beta_k$, and
  $\gamma_\mathrm{NL}$ copied: gfem's modes are $e^{+i\omega t}$, but its
  $\gamma_\mathrm{NL}$ is already in kerrax's $e^{-i\omega t}$. Its
  $\gamma_\mathrm{NL}$ is not its propagation constant `gamma`; do not swap them.
- The carrier must equal a row to $10^{-9}$ relative, since gfem's $\beta_2$,
  $\beta_3$ and $\gamma_\mathrm{NL}$ are exact only on solved rows. Add the
  carrier to the port mode's frequencies rather than interpolating.
- The table route has no Taylor leaves, so a gradient never meets gfem's
  $\beta_k$; the arrays may be traced, the frequencies may not.
- For a 2D line port, $\gamma_\mathrm{NL}$ is in 1/W and $|A|^2$ is read as W/m.
- A table that does not span the grid's spectrum continues $\beta$ linearly;
  check `energy_outside_band`
  ([Tabulated dispersion](dispersion-table.md)).
- Rings from numbers instead of a mode solve:
  [Rings from D1, D2, κ](coupled-mode.md).
