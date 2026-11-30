r"""Gradient of the converted comb power with respect to coupler, length and dispersion.

The ring of `soliton_comb.py` is pumped at fixed power and fixed detuning in
rad/s (the laser follows the resonance, not the other way round). The objective
is the power in the comb lines other than the pump's, over the pump power,

$$C=\frac1P\sum_{\mu\neq0}P_\mu,$$

of the single soliton that `steady_state` finds. Steady states are
differentiated implicitly, with one linear solve per gradient and no stepping
through time. The gradients with respect to the power coupling $\theta$, the
round-trip length $L$ and the group-velocity dispersion $\beta_2$ come from one
reverse sweep; a central finite difference checks each. The length is the
instructive one: on a fixed grid it moves the free spectral range away from the
grid's window, which the equation keeps right through its frame term.
"""

import math
import time

import jax
import jax.numpy as jnp
from soliton_comb import F2, N_MODES, ZETA0, docs_ring

import kerrax as kx

# Central differences with a step of 1e-4 relative. The truncation error is
# $h^2C'''/6$, about $10^{-8}$ of the derivative for a function varying on the
# scale of its argument; the round-off error is the residual of the Newton
# solve (about $10^{-16}$ of $C$) over $h$, about $10^{-12}$ of it. The
# implicit derivative is exact to the GMRES tolerance of $10^{-14}$.
STEP = 1e-4


def main() -> None:
    """Run the example and print its results."""
    start = time.perf_counter()
    ring = docs_ring()
    grid = ring.grid(N_MODES)
    pump = kx.Pump.from_normalised(
        ring, grid, normalised_pump=math.sqrt(F2), normalised_detuning=ZETA0
    )
    state = kx.steady_state(kx.soliton_ansatz(ring, grid, pump), ring, grid, pump=pump)

    def converted(coupling, length, beta_2):
        wg = ring.waveguide.replace(
            dispersion=ring.waveguide.dispersion.at[0].set(beta_2)
        )
        resonator = ring.replace(waveguide=wg, coupling=coupling, length=length)
        s = kx.steady_state(state, resonator, grid, pump=pump)
        return jnp.sum(s.comb_power[1:]) / pump.power

    args = (ring.coupling, ring.length, ring.waveguide.dispersion[0])
    value = converted(*args)
    grads = jax.grad(converted, argnums=(0, 1, 2))(*args)
    print(f"converted power over pump power: {float(value):.6e}")
    for k, name in enumerate(("coupling", "length", "beta_2")):
        h = STEP * float(args[k])
        up = list(args)
        down = list(args)
        up[k] = args[k] + h
        down[k] = args[k] - h
        fd = (converted(*up) - converted(*down)) / (2.0 * h)
        print(
            f"d/d{name}: autodiff {float(grads[k]):+.6e}, "
            f"finite difference {float(fd):+.6e}"
        )
    print(f"wall time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
