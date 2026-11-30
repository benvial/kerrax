# Two-photon absorption

<!-- type: how-to -->

How do I add two-photon absorption to a waveguide? Give `gamma` a complex
value: the real part is the Kerr nonlinearity and the imaginary part is the
two-photon loss, both in 1/(W m). From a measured $n_2$ and
$\beta_\mathrm{TPA}$ in an effective area $A_\mathrm{eff}$ (the numbers below
are a silicon wire at 1550 nm):

$$
\gamma=\frac{2\pi n_2}{\lambda A_\mathrm{eff}}+\frac{i}{2}\frac{\beta_\mathrm{TPA}}{A_\mathrm{eff}},
$$

so that the field decays as $\partial_zA=-\mathrm{Im}\,\gamma\,|A|^2A$ and the
power as $\partial_zP=-2\,\mathrm{Im}\,\gamma\,P^2$.

```python
import math

import jax.numpy as jnp

import kerrax as kx

wavelength = 1550e-9  # m
n2 = 4.5e-18  # m^2/W
beta_tpa = 0.8e-11  # m/W, 0.8 cm/GW
area = 0.1e-12  # m^2, effective area 0.1 um^2
gamma = 2 * math.pi * n2 / (wavelength * area) + 0.5j * beta_tpa / area
print(f"gamma = {gamma.real:.1f} + {gamma.imag:.1f}i 1/(W m)")

grid = kx.Grid(n_points=64, time_window=1e-12, carrier_wavelength=wavelength)
wire = kx.Waveguide(
    dispersion=jnp.array([]),  # no dispersion: the pure nonlinear loss
    gamma=gamma,
    carrier_frequency=grid.carrier_frequency,
)
power = 0.5  # W, a flat envelope
flat = jnp.sqrt(power) * jnp.ones(grid.n_points)
z = jnp.linspace(0.0, 0.02, 5)  # m
run = kx.propagate(flat, wire, grid, z=z)
simulated = run.power[:, 0] / power  # transmitted fraction of the power
exact = 1 / (1 + 2 * gamma.imag * power * z)  # solves dP/dz = -2 Im(gamma) P^2
print("simulated", [f"{float(x):.4f}" for x in simulated])
print("exact    ", [f"{float(x):.4f}" for x in exact])
```

```text
gamma = 182.4 + 40.0i 1/(W m)
simulated ['1.0000', '0.8333', '0.7143', '0.6250', '0.5556']
exact     ['1.0000', '0.8333', '0.7143', '0.6250', '0.5556']
```

## Check your results

The flat envelope has the closed form shown, and the two lists above agree: it
is the check that the sign and the factor of two are what you expect. A
negative imaginary part is two-photon gain and raises a `ValueError`; a code in
the $e^{+i\omega t}$ convention writes loss as $\mathrm{Im}\,\gamma<0$, so
conjugate its $\gamma$ before passing it here.

## Limits

- The Raman fraction $f_R$ applies to $\mathrm{Re}\,\gamma$ only, never to
  $\mathrm{Im}\,\gamma$: the two-photon loss is instantaneous. See
  [Choose a Raman model](raman-model.md).
- Free-carrier absorption and dispersion, which follow two-photon absorption in
  silicon at high repetition rate, are not modelled. The loss is the
  instantaneous $|A|^2$ term only.
- `gamma` may be a {py:obj}`kerrax.Tabulated` with complex values, but only its
  value at the carrier is read: the dependence of $\beta_\mathrm{TPA}$ on
  frequency across the pulse is not included.
- In a resonator the same complex `gamma` gives a complex Kerr shift per
  photon $g_0$, whose imaginary part is the two-photon loss
  ([Rings from D1, D2, κ](coupled-mode.md)).
- A gfem result with a complex $\gamma_\mathrm{NL}$ arrives with its imaginary
  part intact ([Waveguides from gfem](from-gfem.md)).
