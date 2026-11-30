# kerrax

Differentiable pulse propagation in JAX. kerrax solves the generalized nonlinear
Schrödinger equation (GNLSE) for the slowly varying envelope $A(z,T)$ of a pulse in a
waveguide,

$$
\frac{\partial A}{\partial z}=\hat DA+i\gamma\Big(1+\frac{i}{\omega_0}
\frac{\partial}{\partial T}\Big)\Big[A\big((1-f_R)|A|^2+f_R\,h_R*|A|^2\big)\Big],
$$

with dispersion and loss $\hat D$ (Taylor coefficients $\beta_k$ or a tabulated
$\beta(\omega)$), the Kerr coefficient $\gamma$ (complex for two-photon absorption),
the Raman response $h_R$ and self-steepening. Propagation is an adaptive
solver (fourth-order RK4IP, or a second-order split step); every input, the pulse, the waveguide
and the length, can be differentiated with `jax.grad`.

Conventions are SI, $e^{-i\omega t}$ time dependence, the retarded frame of the
group velocity at the carrier, and double precision (switched on when kerrax is
imported). They are written out in `kerrax.conventions`.

## Install

From a clone of the repository:

```bash
pip install -e .
```

## A supercontinuum

A 10 kW sech pulse ($T_0=28.4$ fs) at 835 nm in 15 cm of photonic-crystal fibre
with Kerr nonlinearity, Raman scattering, self-steepening and dispersion up to
$\beta_{10}$ (the first three coefficients are shown; the full set is in
`examples/supercontinuum.py`):

```python
import jax.numpy as jnp
import kerrax as kx

grid = kx.Grid(n_points=2**14, time_window=12.5e-12, carrier_wavelength=835e-9)
fiber = kx.Waveguide(
    dispersion=jnp.array([-1.1830e-26, 8.1038e-41, -9.5205e-56]),  # beta_2.. in s^k/m
    gamma=0.11,  # 1/(W m)
    raman=kx.DampedOscillator(),  # silica, f_R = 0.18
)  # self-steepening defaults to 1/omega_0
pulse = kx.sech_pulse(grid, peak_power=10e3, t0=28.4e-15)
result = kx.propagate(pulse, fiber, grid, z=jnp.linspace(0.0, 0.15, 101))
esd = jnp.fft.fftshift(result.energy_spectral_density, axes=-1)  # (101, N), J/Hz
wavelength = jnp.fft.fftshift(grid.wavelength)  # m, NaN where omega <= 0
```

`result.envelope`, `result.spectrum`, `result.power` and `result.energy` hold the
other views of the same snapshots.

## Gradients

The gradient of the energy beyond 1 µm with respect to $\gamma$, to the whole
waveguide and to the length (`examples/gradient.py` also checks them by finite
differences):

```python
import jax

band = jnp.asarray(jnp.nan_to_num(grid.wavelength, nan=0.0) > 1.0e-6)


def red_energy(env, wg, length):
    r = kx.propagate(env, wg, grid, z=length)
    return jnp.sum(r.energy_spectral_density[-1] * band) / grid.time_window


d_gamma = jax.grad(
    lambda g: red_energy(
        pulse,
        kx.Waveguide(dispersion=fiber.dispersion, gamma=g, raman=fiber.raman),
        0.15,
    )
)(0.11)
d_fiber = jax.grad(red_energy, argnums=1)(
    pulse, fiber, 0.15
)  # a Waveguide of gradients
d_length = jax.grad(red_energy, argnums=2)(pulse, fiber, 0.15)
```

## Waveguides from gfem

[gfem](https://github.com/benvial/gfem), a finite-element package for waveguide modes,
computes $\beta(\omega)$, losses and Kerr coefficients of a cross-section.
`Waveguide.from_gfem(mode, kerr, carrier_frequency=..., dispersion="taylor")`
(or `"table"`) reads the attributes of its result objects and converts them to
kerrax's conventions. kerrax does not import gfem and does not need it; the
arrays can also come from anywhere through `Waveguide.from_gfem_arrays`.

```python
fiber = kx.Waveguide.from_gfem(
    mode, kerr, carrier_frequency=scipy.constants.c / 1.55e-6, dispersion="taylor"
)
```
