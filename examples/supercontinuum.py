"""Supercontinuum in a photonic-crystal fibre.

A 10 kW sech pulse ($T_0=28.4$ fs) at 835 nm is launched into 15 cm of fibre
with higher-order dispersion, Kerr nonlinearity, Raman scattering and
self-steepening. The script prints how far the spectrum reaches at the end.
"""

import time

import jax.numpy as jnp
import numpy as np

import kerrax as kx

# Taylor coefficients $\beta_2,\dots,\beta_{10}$ in s$^k$/m
# ($1\,\mathrm{ps}^k/\mathrm{km}=10^{-(12k+3)}\,\mathrm{s}^k/\mathrm{m}$).
BETAS = [
    -1.1830e-26,
    8.1038e-41,
    -9.5205e-56,
    2.0737e-70,
    -5.3943e-85,
    1.3486e-99,
    -2.5495e-114,
    3.0524e-129,
    -1.7140e-144,
]
LENGTH = 0.15  # m


def main() -> None:
    """Run the example and print its results."""
    grid = kx.Grid(n_points=2**14, time_window=12.5e-12, carrier_wavelength=835e-9)
    fiber = kx.Waveguide(
        dispersion=jnp.array(BETAS),
        gamma=0.11,  # 1/(W m)
        raman=kx.DampedOscillator(),  # silica, $f_R=0.18$
    )  # self-steepening defaults to 1/omega_0
    pulse = kx.sech_pulse(grid, peak_power=10e3, t0=28.4e-15)

    start = time.perf_counter()
    result = kx.propagate(pulse, fiber, grid, z=jnp.linspace(0.0, LENGTH, 101))
    result.envelope.block_until_ready()
    wall = time.perf_counter() - start

    esd = np.asarray(result.energy_spectral_density[-1])
    wavelength = np.asarray(grid.wavelength)
    above = (esd > esd.max() * 1e-3) & np.isfinite(wavelength)  # within 30 dB
    energy = np.asarray(result.energy)
    print(
        f"-30 dB edges: {wavelength[above].min() * 1e9:.0f} nm to "
        f"{wavelength[above].max() * 1e9:.0f} nm"
    )
    print(f"energy in {energy[0] * 1e9:.4f} nJ, out {energy[-1] * 1e9:.4f} nJ")
    print(f"accepted steps: {int(result.n_steps)}")
    print(f"wall time: {wall:.1f} s")


if __name__ == "__main__":
    main()
