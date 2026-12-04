# kerrax

Differentiable nonlinear optics in JAX, for waveguides and Kerr microresonators.
kerrax propagates pulses along a waveguide with the generalized nonlinear
Schrödinger equation (GNLSE) and drives ring resonators with the
Lugiato-Lefever equation (LLE), both in SI units, and every input can be
differentiated with `jax.grad`. The GNLSE describes the slowly varying envelope
$A(z,T)$ of a pulse in a waveguide,

$$
\frac{\partial A}{\partial z}=\hat DA+i\gamma\Big(1+\frac{i}{\omega_0}
\frac{\partial}{\partial T}\Big)\Big[A\big((1-f_R)|A|^2+f_R\,h_R*|A|^2\big)\Big],
$$

with dispersion and loss $\hat D$ (Taylor coefficients $\beta_k$ or a tabulated
$\beta(\omega)$), the Kerr coefficient $\gamma$ (complex for two-photon absorption),
the Raman response $h_R$ and self-steepening. Propagation is an adaptive
solver (fourth-order RK4IP, or a second-order split step).

Conventions are SI, $e^{-i\omega t}$ time dependence, the retarded frame of the
group velocity at the carrier (the fast time within a round trip for
resonators), and double precision (switched on when kerrax is
imported). They are written out in `kerrax.conventions`.

## Install

From PyPI: `pip install kerrax`

From a clone of the repository: `pip install -e .`

Documentation: <https://bvial.info/kerrax/>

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

`result.envelope`, `.spectrum`, `.power` and `.energy` are other views.

## Gradients

The gradient of the energy beyond 1 µm with respect to the whole waveguide (its
$\gamma$ included) and to the length (`examples/gradient.py` also checks them by finite
differences):

```python
import jax

band = jnp.asarray(jnp.nan_to_num(grid.wavelength, nan=0.0) > 1.0e-6)


def red_energy(env, wg, length):
    r = kx.propagate(env, wg, grid, z=length)
    return jnp.sum(r.energy_spectral_density[-1] * band) / grid.time_window


d_fiber = jax.grad(red_energy, argnums=1)(pulse, fiber, 0.15)  # d_fiber.gamma, ...
d_length = jax.grad(red_energy, argnums=2)(pulse, fiber, 0.15)
```

## A soliton microcomb

A ring resonator is a loop of waveguide of length $L$, coupled to a bus by a power
fraction $\theta$ per pass and pumped by a laser of power $P$ below the resonance
$\omega_0$ (positive, red detuning $\omega_0-\omega_p$). kerrax solves the mean-field
LLE for the intracavity field $E(t,\tau)$, in slow time $t$ and fast time $\tau$,

$$
t_R\frac{\partial E}{\partial t}=\Big(-\frac\theta2-i\delta_0+L\hat D\Big)E
+L\hat N(E)+\sqrt{\theta P},
$$

with the waveguide's $\hat D$ and $\hat N$ of the GNLSE, $t_R=Ln_g/c$ and
$\delta_0=t_R(\omega_0-\omega_p)$. The single dissipative Kerr soliton of a critically
coupled 100 µm silicon-nitride ring, found by Newton's method:

```python
import math
from scipy.constants import c  # SciPy is installed with JAX

wavelength, group_index = 1550e-9, 2.1  # m, the pumped resonance
length = 2 * math.pi * 100e-6  # m, radius 100 um
alpha = 2 * math.pi * group_index / (wavelength * 2e6)  # 1/m, intrinsic Q of 2e6
waveguide = kx.Waveguide(  # beta_2 in s^2/m (anomalous), gamma in 1/(W m)
    dispersion=jnp.array([-60e-27]),
    gamma=1.0,
    alpha=alpha,
    carrier_frequency=c / wavelength,
)
ring = kx.Resonator(  # critical coupling
    waveguide=waveguide, length=length, coupling=alpha * length, group_index=group_index
)
grid = ring.grid(512)  # one bin per resonance; the window is the round trip
pump = kx.Pump.from_normalised(
    ring, grid, normalised_pump=math.sqrt(6.0), normalised_detuning=4.0
)  # 68 mW, 387 MHz red of the resonance
state = kx.steady_state(kx.soliton_ansatz(ring, grid, pump), ring, grid, pump=pump)
kappa = ring.coupled_mode_parameters(grid).linewidth  # rad/s
```

`state.comb_power` is the through-port power per line in W, `state.transmission` its
total over $P$, `state.repetition_rate` the line spacing in Hz and `state.success`
tells whether Newton converged (`examples/soliton_comb.py`). Starting each solve from
the previous state walks the soliton along the detuning until it ceases to exist
(past $\zeta_0=7.25$; $\pi^2f^2/8=7.40$); `throw=False` returns the failure:

```python
options, previous = kx.SteadyStateOptions(throw=False), state
for zeta0 in jnp.arange(4.25, 9.0, 0.25):  # zeta_0 = 2 detuning / kappa
    p = pump.replace(detuning=zeta0 * kappa / 2)
    candidate = kx.steady_state(previous, ring, grid, pump=p, options=options)
    if not candidate.success:
        break  # past the end of the soliton's existence range
    previous = candidate
```

The derivative of the converted power (lines other than the pump's, over $P$) with
respect to the coupling, at fixed pump power and detuning in rad/s, is implicit in
the steady state (`examples/comb_gradient.py` adds the length and $\beta_2$):

```python
def converted(coupling):
    s = kx.steady_state(state, ring.replace(coupling=coupling), grid, pump=pump)
    return jnp.sum(s.comb_power[1:]) / pump.power


d_coupling = jax.grad(converted)(ring.coupling)
```

The experiment's route sweeps the laser across the resonance from vacuum noise: the
transmission steps up as solitons are lost, and how many remain depends on the noise
(`examples/soliton_steps.py`). `evolve` takes at most `max_steps` per segment between
two snapshots, hence the dense `t`. Newton converges from such a field only when one
soliton is left, and gradients through the chaotic stage grow exponentially: use
`steady_state` for the gradient of a steady comb.

```python
duration = 300 / kappa  # s, 300 photon lifetimes
ends = kappa * jnp.array([-1.0, 3.5])  # detuning, normalised -2 to 7
scan = kx.DetuningScan(t=jnp.array([0.0, duration]), detuning=ends)
noise = kx.vacuum_noise(ring, grid, key=jax.random.key(0))
snapshots = jnp.linspace(0.0, duration, 301)  # one per photon lifetime
run = kx.evolve(noise, ring, grid, pump=pump.replace(detuning=scan), t=snapshots)
trace = run.transmission  # (301,), against run.detuning in rad/s
```

## Waveguides from gfem

[gfem](https://github.com/benvial/gfem), a finite-element package for waveguide modes,
computes $\beta(\omega)$, losses and Kerr coefficients of a cross-section.
`Waveguide.from_gfem(mode, kerr, carrier_frequency=..., dispersion="taylor")`
(or `"table"`) reads its result objects and converts them to kerrax's conventions;
kerrax does not import gfem (`Waveguide.from_gfem_arrays` takes plain arrays).

```python
fiber = kx.Waveguide.from_gfem(
    mode, kerr, carrier_frequency=c / 1.55e-6, dispersion="taylor"
)
```

A ring is gfem's bent mode with the length of its reference arc, or coupled-mode
numbers in rad/s:

```python
ring = kx.Resonator(
    waveguide=kx.Waveguide.from_gfem(
        bent, kerr, carrier_frequency=c / 1.55e-6, dispersion="table"
    ),
    length=2 * math.pi * bent.bend.radius,
    coupling=theta,
)
ring = kx.Resonator.from_coupled_mode(
    carrier_frequency=c / 1550e-9,  # Hz
    d1=2 * math.pi * 227.21e9,
    dispersion=jnp.array([2 * math.pi * 2.78e6]),  # D_2
    g0=2 * math.pi * 0.662,
    intrinsic_linewidth=2 * math.pi * 96.7e6,
    external_linewidth=2 * math.pi * 96.7e6,
    length=2 * math.pi * 100e-6,
)
```

`ring.coupled_mode_parameters(grid)` returns them back; its round-trip
$D_\mathrm{int}$ agrees with a measured resonance one to first order in
$\beta_2\Omega/\beta_1$.
