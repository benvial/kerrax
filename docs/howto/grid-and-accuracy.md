# Grid and accuracy

<!-- type: how-to -->

How do I choose the grid and the solver options so that a spectrum can be
trusted? Treat them as three separate knobs, and converge each in turn on the
quantity you care about: the number of points $N$ at a fixed time window $T_w$,
the window itself, and the tolerance `rtol`. The case is a third-order soliton
at 835 nm with Raman scattering and a positive $\beta_3$, which radiates a
dispersive wave about 70 THz from the carrier, $\Omega\simeq-3\beta_2/\beta_3$:

```python
import warnings

import jax.numpy as jnp

import kerrax as kx

beta2, beta3, gamma, t0 = -11.83e-27, 8.1038e-41, 0.11, 50e-15
power = kx.soliton_peak_power(beta2=beta2, gamma=gamma, t0=t0, order=3)  # W
z = jnp.array([0.0, 0.3])  # m


def spectrum(n_points, window, **options):
    """Final energy spectral density (J/Hz, centred) and the run."""
    grid = kx.Grid(n_points=n_points, time_window=window, carrier_wavelength=835e-9)
    fiber = kx.Waveguide(
        dispersion=jnp.array([beta2, beta3]),
        gamma=gamma,
        raman=kx.DampedOscillator(),
        carrier_frequency=grid.carrier_frequency,
    )
    pulse = kx.sech_pulse(grid, peak_power=power, t0=t0)
    run = kx.propagate(pulse, fiber, grid, z=z, options=kx.SolverOptions(**options))
    return jnp.fft.fftshift(run.energy_spectral_density[-1]), run


def difference(esd, reference):
    """Largest difference of two centred spectra, as a fraction of the peak."""
    n = esd.shape[0]
    middle = reference.shape[0] // 2
    reference = reference[middle - n // 2 : middle + n // 2]  # same frequencies
    return float(jnp.max(jnp.abs(esd - reference)) / jnp.max(reference))


reference, _ = spectrum(2**12, 8e-12)
for n_points in (2**9, 2**10, 2**11):
    esd, run = spectrum(n_points, 8e-12)
    edge = float(10 * jnp.log10(jnp.max(jnp.array([esd[0], esd[-1]])) / jnp.max(esd)))
    print(
        f"N = {n_points:4d}: edge {edge:4.0f} dB, "
        f"differs from N = 4096 by {difference(esd, reference):.0e} of the peak"
    )
```

```text
N =  512: edge  -21 dB, differs from N = 4096 by 1e+00 of the peak
N = 1024: edge  -13 dB, differs from N = 4096 by 1e+00 of the peak
N = 2048: edge  -86 dB, differs from N = 4096 by 2e-05 of the peak
```

Two checks say when $N$ is enough. The spectrum at the two edges of the grid
(in dB below its peak) must be small: here it falls from $-13$ dB at 1024
points to $-86$ dB at 2048, once the grid reaches the dispersive wave, and
energy that does not fit wraps around to the other edge. And the result must
stop changing when $N$ doubles, as it does between 2048 and 4096 points.

## The tolerance

`rtol` bounds the local error of each step against the field's norm. The error
of the final spectrum against a very tight run on the same grid falls with it;
the cost is the number of accepted steps, shown in `run.n_steps`:

```python
tight, _ = spectrum(2**11, 8e-12, rtol=1e-9, max_steps=20000)
for rtol in (1e-3, 1e-5, 1e-6, 1e-7):
    esd, run = spectrum(2**11, 8e-12, rtol=rtol)
    print(
        f"rtol {rtol:.0e}: differs by {difference(esd, tight):.0e} of the peak, "
        f"{int(run.n_steps)} accepted steps"
    )
esd, run = spectrum(2**11, 8e-12, method="split_step", rtol=1e-6, max_steps=20000)
print(
    f"split step, rtol 1e-06: differs by {difference(esd, tight):.0e}, "
    f"{int(run.n_steps)} steps"
)
```

```text
rtol 1e-03: differs by 6e-03 of the peak, 68 accepted steps
rtol 1e-05: differs by 7e-04 of the peak, 223 accepted steps
rtol 1e-06: differs by 5e-05 of the peak, 411 accepted steps
rtol 1e-07: differs by 3e-06 of the peak, 742 accepted steps
split step, rtol 1e-06: differs by 3e-05, 1635 steps
```

The default `"rk4ip"` is fourth order; `"split_step"` is second order and needs
about four times the steps for a comparable error here.

## The time window

The window must hold the pulse and everything that walks away from it during
the propagation, or the wrapped-around part lands on the pulse. Treat it like
$N$: enlarge it until the spectrum stops changing. Shrinking it at fixed $N$
shows the failure, and doubling it at fixed $\Delta t$ (so $N$ doubles too)
shows the convergence; every second bin of the longer run is a bin of the
shorter one, and the spectral density in J/Hz does not depend on the window.

```python
for window in (2e-12, 4e-12, 8e-12):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the Raman response wraps in a short window
        esd, _ = spectrum(2**11, window)
    print(f"window {window * 1e12:.0f} ps: differs by {difference(esd, tight):.0e}")
longer, _ = spectrum(2**12, 16e-12)  # the same time step as 2**11 in 8 ps
print(f"8 ps against 16 ps: differs by {difference(tight, longer[::2]):.0e}")
```

```text
window 2 ps: differs by 1e+00
window 4 ps: differs by 1e+00
window 8 ps: differs by 5e-05
8 ps against 16 ps: differs by 5e-05
```

With a Raman response, `RamanWindowWarning` is the cheap early warning: it
appears when the window is shorter than ten decay times of the response
([Choose a Raman model](raman-model.md)). It is not triggered by walk-off, so
check the window against the delay of your fastest spectral component.

## The step budget

`max_steps` is the number of accepted-step slots per segment, a segment being
the stretch between two snapshot positions `z`. A run that needs more raises
{py:obj}`kerrax.PropagationError`; `throw=False` returns `success=False` and
NaN from the failing segment on. The run above takes 411 steps, which a single
segment of 200 slots cannot hold; adding snapshot positions gives each segment
its own budget:

```python
for z_positions in (z, jnp.linspace(0.0, 0.3, 9)):
    grid = kx.Grid(n_points=2**11, time_window=8e-12, carrier_wavelength=835e-9)
    fiber = kx.Waveguide(
        dispersion=jnp.array([beta2, beta3]),
        gamma=gamma,
        raman=kx.DampedOscillator(),
        carrier_frequency=grid.carrier_frequency,
    )
    pulse = kx.sech_pulse(grid, peak_power=power, t0=t0)
    options = kx.SolverOptions(max_steps=200, throw=False)
    run = kx.propagate(pulse, fiber, grid, z=z_positions, options=options)
    print(f"{len(z_positions) - 1} segment(s): success {bool(run.success)}")
```

```text
1 segment(s): success False
8 segment(s): success True
```

Raising `max_steps` is the other fix; a larger budget costs a gradient little
memory (see Limits).

The same options govern {py:obj}`kerrax.evolve`, where the segments are the
intervals between snapshot times: a long evolution needs dense snapshot times,
not only a large `max_steps`.

## Limits

- A gradient's memory grows only as the square root of the budget: about
  $(2\sqrt{\mathtt{max\_steps}}+2m)N$ complex numbers, plus a few tens of
  fields (measured with jax 0.12.1 on CPU), for $m$ snapshots on $N$ points.
- Under `vmap` with a schedule per member every slot runs, so there size
  `max_steps` two to four times the expected count, not more.
- Convergence in $N$ and in `rtol` is checked on one quantity; a different
  observable (a narrow line far from the peak) may need more.
- A resonator's window is its round-trip time and its $N$ is the number of
  modes, not a free choice of window: see
  [Rings from D1, D2, κ](coupled-mode.md).
- The time stepping is described in the [stepping theory](../theory/stepping.md).
