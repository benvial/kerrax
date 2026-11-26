r"""Gradient of the red-shifted energy with respect to fibre and length.

The objective is the energy beyond 1 um after the fibre of the supercontinuum
example. The gradients with respect to the nonlinear coefficient $\gamma$, the
group-velocity dispersion $\beta_2$ and the length $L$ come from one reverse
sweep each; a central finite difference checks every one.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

import kerrax as kx

BETAS = [-1.1830e-26, 8.1038e-41, -9.5205e-56, 2.0737e-70, -5.3943e-85]
GAMMA = 0.11  # 1/(W m)
LENGTH = 0.03  # m


def main() -> None:
    """Run the example and print its results."""
    grid = kx.Grid(n_points=2**12, time_window=12.5e-12, carrier_wavelength=835e-9)
    pulse = kx.sech_pulse(grid, peak_power=10e3, t0=28.4e-15)
    band = jnp.asarray(np.nan_to_num(grid.wavelength, nan=0.0) > 1.0e-6)

    def red_energy(gamma, beta_2, length):
        fiber = kx.Waveguide(
            dispersion=jnp.array(BETAS).at[0].set(beta_2),
            gamma=gamma,
            raman=kx.DampedOscillator(),
        )
        r = kx.propagate(pulse, fiber, grid, z=length)
        # sum of $|\tilde A|^2$ over the band times $\Delta f$: the energy in J.
        return jnp.sum(r.energy_spectral_density[-1] * band) / grid.time_window

    args = (GAMMA, BETAS[0], LENGTH)
    start = time.perf_counter()
    value = red_energy(*args)
    grads = jax.grad(red_energy, argnums=(0, 1, 2))(*args)
    wall = time.perf_counter() - start
    print(f"energy beyond 1 um: {float(value):.6e} J")

    # Central differences with a step of 1e-5 relative. The band energy is a
    # rough function of the parameters (interfering spectral components), so a
    # step of 1e-3 averages over its wiggles; 1e-5 resolves them, while the
    # round-off error (1e-16 times the total energy of 5e-10 J, divided by the
    # step) stays about nine orders below the gradients. The adaptive step
    # selection (rtol 1e-6) limits the agreement to about 1e-3 relative.
    for k, name in enumerate(("gamma", "beta_2", "length")):
        h = 1e-5 * args[k]
        up = list(args)
        down = list(args)
        up[k] += h
        down[k] -= h
        fd = (red_energy(*up) - red_energy(*down)) / (2.0 * h)
        print(
            f"d/d{name}: autodiff {float(grads[k]):+.6e}, "
            f"finite difference {float(fd):+.6e}"
        )
    print(f"wall time: {wall:.1f} s (value and gradients)")


if __name__ == "__main__":
    main()
