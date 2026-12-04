# Release notes

## Unreleased

- The reverse-mode memory of gradients through `propagate` and `evolve` grows with the square root of `max_steps`, not linearly, so a large step budget is cheap to differentiate. See [Gradients through the solvers](../theory/gradients.md).
- Second derivatives through `propagate`, `evolve` and `steady_state` are now right. Before, they were silently wrong without an explicit `schedule`, NaN where the field is exactly zero, and NaN or wrong for forward-over-forward through `steady_state`. Second derivatives through `homogeneous_state`, and through a solve seeded by it or by `soliton_ansatz`, were wrong too and are fixed.
- Where a failed run (`throw=False`) has a NaN field, its derivatives are NaN in every mode and order, also when no step was accepted. Before, reverse mode returned 0 for the waveguide, resonator and pump parameters in that case.
- kerrax ships `py.typed`, so type checkers use its annotations; the classifiers now list Python 3.12 to 3.14.

## 0.1.0

First release, pre-alpha (the API may change): the generalized nonlinear
Schrödinger equation for pulses in waveguides, the Lugiato-Lefever equation for
Kerr microresonators, and gradients through both.

Full notes: [GitHub releases](https://github.com/benvial/kerrax/releases).
