# API reference

Every public name is documented once. `import kerrax as kx` re-exports the
names you need, so `kerrax.Waveguide` and `kx.Waveguide` are the same object;
links accept either spelling. The package page holds the classes and functions
(`Waveguide`, `Grid`, the pulse constructors, `propagate`, `Resonator`, `Pump`,
`evolve`, `steady_state`, the Raman responses and the soliton helpers); the
sign, unit and Fourier conventions and the exceptions have their own pages.

## Public names in workflow order

| Step | Names |
|---|---|
| Describe the waveguide | {py:class}`~kerrax.Waveguide`, {py:func}`~kerrax.alpha_from_db`, {py:class}`~kerrax.Tabulated` |
| Choose the Raman response | {py:class}`~kerrax.RamanResponse`, {py:class}`~kerrax.DampedOscillator`, {py:class}`~kerrax.LinAgrawal`, {py:class}`~kerrax.HollenbeckCantrell`, {py:class}`~kerrax.SampledRaman` |
| Discretise time | {py:class}`~kerrax.Grid` |
| Build the input pulse | {py:func}`~kerrax.sech_pulse`, {py:func}`~kerrax.gaussian_pulse` |
| Size the problem | {py:func}`~kerrax.dispersion_length`, {py:func}`~kerrax.nonlinear_length`, {py:func}`~kerrax.soliton_order`, {py:func}`~kerrax.soliton_peak_power`, {py:func}`~kerrax.soliton_period` |
| Propagate along the waveguide | {py:func}`~kerrax.propagate`, {py:class}`~kerrax.SolverOptions`, {py:class}`~kerrax.StepSchedule`, {py:class}`~kerrax.PropagationResult` |
| Describe the ring | {py:class}`~kerrax.Resonator`, {py:class}`~kerrax.Pump`, {py:class}`~kerrax.DetuningScan`, {py:class}`~kerrax.CoupledModeParameters` |
| Start the intracavity field | {py:func}`~kerrax.homogeneous_state`, {py:func}`~kerrax.soliton_ansatz`, {py:func}`~kerrax.vacuum_noise` |
| Evolve in slow time | {py:func}`~kerrax.evolve`, {py:class}`~kerrax.EvolutionResult` |
| Solve for the steady state | {py:func}`~kerrax.steady_state`, {py:class}`~kerrax.SteadyStateOptions`, {py:class}`~kerrax.SteadyState` |
| Handle failures | {py:exc}`~kerrax.PropagationError`, {py:exc}`~kerrax.SteadyStateError`, {py:exc}`~kerrax.RamanWindowWarning` |

```{toctree}
:maxdepth: 1

kerrax/index
kerrax/conventions/index
kerrax/errors/index
```
