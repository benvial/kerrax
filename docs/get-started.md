# Get started

kerrax propagates pulses along a waveguide with the generalized nonlinear
Schrödinger equation (GNLSE) and drives Kerr microresonators with the
Lugiato-Lefever equation (LLE), in SI units, and every input can be
differentiated with `jax.grad`. The sign convention is $e^{-i\omega t}$ with
$+i\gamma|A|^2A$; [Conventions](conventions.md) writes out every unit and sign.

## Install

kerrax needs Python {{ python }} or later. Install it from PyPI:

```bash
pip install kerrax   # or: uv pip install kerrax
```

For a development install, from a clone of the repository:

```bash
git clone https://github.com/benvial/kerrax
cd kerrax
uv pip install -e .   # or: pip install -e .
```

Importing kerrax switches JAX to double precision for the whole process: the
spectra of a supercontinuum span more than 100 dB, which single precision
cannot hold.

## A pulse in a fibre (GNLSE)

A 10 kW sech pulse at 835 nm in 15 cm of photonic-crystal fibre, with Kerr
nonlinearity, Raman scattering and self-steepening. `BETAS` holds the
dispersion coefficients $\beta_2,\dots,\beta_{10}$ in s$^k$/m and `LENGTH` is
0.15 m; both are defined in `examples/supercontinuum.py`, which also prints how
far the spectrum reaches.

```{literalinclude} ../examples/supercontinuum.py
:language: python
:start-at: grid = kx.Grid
:end-at: result = kx.propagate
:dedent: 4
```

`result.envelope`, `result.spectrum`, `result.power` and `result.energy` are
views of the same run, and `result.energy_spectral_density` is in J/Hz.

## A soliton in a ring (LLE)

The critically coupled silicon-nitride ring of `examples/soliton_comb.py`: a
`Resonator` built from a waveguide, pumped with the normalised pump
$f^2=6$ and detuning $\zeta_0=4$. Newton's method finds the stationary soliton
from the sech ansatz.

```{literalinclude} ../examples/soliton_comb.py
:language: python
:pyobject: docs_ring
```

```{literalinclude} ../examples/soliton_comb.py
:language: python
:start-at: ring = docs_ring()
:end-at: state = kx.steady_state
:dedent: 4
```

`state.mode_power` is the power of each comb line in W and `state.transmission`
the through-port transmission. `kx.evolve` integrates the same equation in slow
time instead, for a detuning scan.

## Gradients

Every input is a JAX array, so `jax.grad` of a scalar built from a result gives
its sensitivity to a waveguide or a resonator. `examples/gradient.py`
differentiates the energy beyond 1 µm of a supercontinuum with respect to the
whole waveguide and checks it against finite differences.

## Next

- [Conventions](conventions.md): units, signs, Fourier transforms, resonator numbers.
- [API reference](api/index.md): every public name.
