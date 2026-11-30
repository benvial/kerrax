# API reference

Every public name is documented once. `import kerrax as kx` re-exports the
names you need, so `kerrax.Waveguide` and `kx.Waveguide` are the same object;
links accept either spelling. The package page holds the classes and functions
(`Waveguide`, `Grid`, the pulse constructors, `propagate`, `Resonator`, `Pump`,
`evolve`, `steady_state`, the Raman responses and the soliton helpers); the
sign, unit and Fourier conventions and the exceptions have their own pages.

```{toctree}
:maxdepth: 1

kerrax/index
kerrax/conventions/index
kerrax/errors/index
```
