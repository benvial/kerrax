# Choose a Raman model

<!-- type: how-to -->

Which Raman response should I give a waveguide, and what does the choice
change? Pass one of the response classes as `raman=`. Each carries its Raman
fraction $f_R$, the share of $\mathrm{Re}\,\gamma$ that is delayed. The default
`raman=None` is a pure Kerr (instantaneous) waveguide. For silica,
{py:obj}`kerrax.DampedOscillator` is the standard single-oscillator
(Blow-Wood) response, {py:obj}`kerrax.LinAgrawal` adds the Boson peak, and
{py:obj}`kerrax.HollenbeckCantrell` is the 13-mode measured-spectrum fit.

The soliton below is the same in each run; only the response changes. The
quantity printed is the centroid of the spectrum, relative to the carrier,
after 0.3 m:

```python
import jax.numpy as jnp
import numpy as np

import kerrax as kx

grid = kx.Grid(n_points=2**11, time_window=16e-12, carrier_wavelength=835e-9)
beta2, gamma, t0 = -11.83e-27, 0.11, 28.4e-15  # s^2/m, 1/(W m), s
power = kx.soliton_peak_power(beta2=beta2, gamma=gamma, t0=t0)  # W
pulse = kx.sech_pulse(grid, peak_power=power, t0=t0)
offset = np.fft.fftfreq(grid.n_points, grid.dt)  # Hz, natural FFT order


def centroid(raman):
    fiber = kx.Waveguide(
        dispersion=jnp.array([beta2]),
        gamma=gamma,
        raman=raman,
        carrier_frequency=grid.carrier_frequency,
    )
    run = kx.propagate(pulse, fiber, grid, z=jnp.array([0.0, 0.3]))
    esd = np.asarray(run.energy_spectral_density[-1])  # J/Hz
    return float(np.sum(offset * esd) / np.sum(esd))  # Hz


models = {
    "none": None,
    "DampedOscillator": kx.DampedOscillator(),
    "LinAgrawal": kx.LinAgrawal(),
    "HollenbeckCantrell": kx.HollenbeckCantrell(),
}
for name, raman in models.items():
    shift = round(centroid(raman) * 1e-12, 3) + 0.0  # THz; + 0.0 turns -0.0 into 0.0
    line = f"{name:19s} centroid {shift:6.3f} THz"
    if raman is not None:
        line += f", f_R {raman.fraction:.3f}, decay {raman.decay_time * 1e15:6.0f} fs"
    print(line)
```

```text
none                centroid  0.000 THz
DampedOscillator    centroid -0.957 THz, f_R 0.180, decay     32 fs
LinAgrawal          centroid -1.159 THz, f_R 0.245, decay     96 fs
HollenbeckCantrell  centroid -0.966 THz, f_R 0.180, decay   1300 fs
```

The three silica models give a red self-frequency shift of about 1 THz. The
damped oscillator and Hollenbeck-Cantrell agree within 1 %, and Lin-Agrawal,
with its larger fraction, shifts about 20 % more.

## The time window

The response is a periodic kernel on the grid, so it wraps around unless the
time window is at least ten of its decay times; kerrax warns with
{py:obj}`kerrax.RamanWindowWarning` when it is not. The Hollenbeck-Cantrell
response decays over about 1.3 ps, so it needs a window of 13 ps, as above:

```python
import warnings

short = grid.replace(n_points=2**9, time_window=4e-12)
fiber = kx.Waveguide(
    dispersion=jnp.array([beta2]),
    gamma=gamma,
    raman=kx.HollenbeckCantrell(),
    carrier_frequency=short.carrier_frequency,
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    kx.propagate(kx.sech_pulse(short, peak_power=power, t0=t0), fiber, short, z=0.01)
print(caught[0].category.__name__)
```

```text
RamanWindowWarning
```

## Your own response

{py:obj}`kerrax.SampledRaman` takes $h_R(n\Delta t)$ for $n=0,\dots,N-1$, one
sample per grid point and on the grid's own spacing (any other `dt` is
refused). It normalises the samples itself, so only the shape matters. It
cannot know the decay time, so the window check is skipped and the window is
yours to choose. Sampling the damped oscillator gives the closed form's shift
to within 4 % here, where $\Delta t=7.8$ fs is only 1.6 samples per
$\tau_1=12.2$ fs:

```python
t = np.arange(grid.n_points) * grid.dt  # s, t = 0 first
tau1, tau2 = 12.2e-15, 32e-15
h = np.exp(-t / tau2) * np.sin(t / tau1)  # unnormalised
sampled = kx.SampledRaman(samples=h, dt=grid.dt, fraction=0.18)
shift = round(centroid(sampled) * 1e-12, 3)
print(f"SampledRaman        centroid {shift:6.3f} THz")
```

```text
SampledRaman        centroid -0.991 THz
```

## Limits

- The fraction $f_R$ multiplies $\mathrm{Re}\,\gamma$ only; two-photon loss
  stays instantaneous ([Two-photon absorption](two-photon-absorption.md)).
- The closed forms (damped oscillator, Lin-Agrawal) are exact on the grid up to
  the wrap-around; the Hollenbeck-Cantrell and sampled responses are evaluated
  on the grid's $\Delta t$, so their result depends slightly on it.
- The silicon values of the damped oscillator are in its docstring; the
  default $f_R$ of every class is for silica.
- The Raman time $T_R=f_R\int t\,h_R\,\mathrm dt$ is the `raman_time`
  attribute, and the response is defined in [the Raman theory
  page](../theory/raman.md).
