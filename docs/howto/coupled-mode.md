# Rings from D1, D2, κ

<!-- type: how-to -->

How do I build a resonator from the numbers a ring is usually specified by, the
free spectral range $D_1$, the dispersion $D_2$, the Kerr shift per photon
$g_0$ and the linewidths $\kappa_0$, $\kappa_\mathrm{ex}$? Call
{py:obj}`kerrax.Resonator.from_coupled_mode`. Every rate is in rad/s, so a
number quoted as $2\pi\times$ MHz is multiplied by $2\pi\times10^6$:

```python
import math

import jax.numpy as jnp
import numpy as np
from scipy.constants import c

import kerrax as kx

two_pi = 2 * math.pi
ring = kx.Resonator.from_coupled_mode(
    carrier_frequency=c / 1550e-9,  # Hz, the pumped resonance
    d1=two_pi * 227.21e9,  # rad/s
    dispersion=jnp.array([two_pi * 2.78e6]),  # D_2 (then D_3, ...), rad/s
    g0=two_pi * 0.662,  # rad/s
    intrinsic_linewidth=two_pi * 96.7e6,  # kappa_0, rad/s
    external_linewidth=two_pi * 96.7e6,  # kappa_ex, rad/s
    length=two_pi * 100e-6,  # m
)
fiber = ring.waveguide
print(f"group index {float(ring.group_index):.4f}")
print(f"beta_2      {float(fiber.dispersion[0]) * 1e27:.2f} ps^2/km")
print(f"gamma       {float(fiber.gamma) * 1e3:.1f} 1/(W km)")
print(f"alpha       {float(fiber.alpha):.4f} 1/m")
print(f"coupling    {float(ring.coupling):.5f}")
```

```text
group index 2.1000
beta_2      -60.03 ps^2/km
gamma       1000.6 1/(W km)
alpha       4.2560 1/m
coupling    0.00267
```

The rescaling is exact: it converts each number to the per-length quantity of
the waveguide at the round-trip length you give, with $t_R=2\pi/D_1$,

$$
n_g=\frac{ct_R}{L},\quad \beta_k=-\frac{t_RD_k}{LD_1^k},\quad
\gamma=\frac{g_0t_R^2}{\hbar\omega_0L},\quad \alpha=\frac{\kappa_0t_R}{L},
\quad \theta=\kappa_\mathrm{ex}t_R,
$$

and the mean-field equation depends only on the numbers, not on $L$. The
length makes the per-length values physical (a different $L$ with the same
numbers is a different waveguide for the same ring). $g_0$ uses the group
index: it is the Kerr shift for the energy $t_RP$ stored per round trip.

## Back to the numbers

`ring.coupled_mode_parameters(grid)` is the inverse, on the ring's own grid
(`ring.grid(n_modes)`: one bin per resonance, window $t_R$):

```python
numbers = ring.coupled_mode_parameters(ring.grid(16))
print(f"D_1/2pi {float(numbers.d1) / two_pi * 1e-9:.2f} GHz")
print(f"D_2/2pi {float(numbers.d2) / two_pi * 1e-6:.2f} MHz")
print(f"kappa/2pi {float(numbers.linewidth) / two_pi * 1e-6:.1f} MHz")
print(f"threshold power {float(numbers.threshold_power) * 1e3:.2f} mW")
```

```text
D_1/2pi 227.21 GHz
D_2/2pi 2.78 MHz
kappa/2pi 193.4 MHz
threshold power 11.37 mW
```

## A measured integrated dispersion

A measured $D_\mathrm{int}(\mu)$ replaces `dispersion` through
`integrated_dispersion`: an array of $M\ge4$ values in rad/s on the modes
$\mu$ in FFT order (`numbers.mode_index` is the order), with
$D_\mathrm{int}(0)=0$. It becomes a {py:obj}`kerrax.Tabulated`
$\beta(\omega)$ on the nodes $\omega_0+\mu D_1$:

```python
mu = numbers.mode_index  # 0, 1, ..., 7, -8, ..., -1
measured = two_pi * (2.78e6 * mu**2 / 2 + 5e3 * mu**3 / 6)  # D_2 and D_3, rad/s
table_ring = kx.Resonator.from_coupled_mode(
    carrier_frequency=c / 1550e-9,
    d1=two_pi * 227.21e9,
    integrated_dispersion=measured,
    g0=two_pi * 0.662,
    intrinsic_linewidth=two_pi * 96.7e6,
    external_linewidth=two_pi * 96.7e6,
    length=two_pi * 100e-6,
)
again = table_ring.coupled_mode_parameters(table_ring.grid(16))
error = np.max(np.abs(np.asarray(again.integrated_dispersion) - measured))
print("round trip within 1e-10 of max |D_int|:", error < 1e-10 * np.max(measured))
```

```text
round trip within 1e-10 of max |D_int|: True
```

## Limits

- $D_\mathrm{int}$ here is the round-trip quantity
  $-\frac{L}{t_R}[\beta(\omega_0+\mu D_1)-\beta(\omega_0)-\beta_1\mu D_1]$, which
  is the resonance form $\omega_\mu-\omega_0-D_1\mu$ only to first order in
  $\beta_2\Omega/\beta_1$. A measured $D_\mathrm{int}$ is taken as the
  round-trip one.
- The table covers only the nodes you give. A grid with more modes than the
  table has nodes (`ring.grid(64)` for 16 nodes) is refused, so measure or fit
  on at least as many modes as the grid will use.
- A table needs a concrete `d1`: its nodes are static, and a traced `d1` is a
  `TypeError`.
- The coupling must satisfy $0<\theta<1$, and the mean-field equation wants
  $\theta\ll1$; $\kappa_\mathrm{ex}t_R$ outside the interval is a `ValueError`.
- Complex `g0` carries two-photon loss in its imaginary part
  ([Two-photon absorption](two-photon-absorption.md)).
- A ring from a mode solver instead: [Waveguides from gfem](from-gfem.md).
  Where the numbers enter the equation: the
  [Lugiato-Lefever theory](../theory/lle.md).
