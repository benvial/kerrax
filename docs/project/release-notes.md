# Release notes

## Unreleased

- The reverse-mode memory of gradients through `propagate` and `evolve` grows with the square root of `max_steps`, not linearly, so a large step budget is cheap to differentiate. See [Gradients through the solvers](../theory/gradients.md).

## 0.1.0

First release, pre-alpha (the API may change): the generalized nonlinear
Schrödinger equation for pulses in waveguides, the Lugiato-Lefever equation for
Kerr microresonators, and gradients through both.

Full notes: [GitHub releases](https://github.com/benvial/kerrax/releases).
