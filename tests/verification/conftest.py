r"""The ring of the LLE verification tests, shared as a fixture.

A silicon-nitride ring of radius $100\,\mu$m (group index 2.1, $\gamma=1$ /(W m),
carrier 1550 nm) at critical coupling, with the intrinsic quality factor and the
dispersion chosen by each test. Tests import nothing from one another (the
tiers run with ``importlib`` import mode), so the constructor lives here.
"""

import math
from types import SimpleNamespace

import pytest

import kerrax as kx
from kerrax._constants import C

WAVELENGTH = 1550e-9
CARRIER = C / WAVELENGTH
GROUP_INDEX = 2.1
LENGTH = 2 * math.pi * 100e-6
ROUND_TRIP = LENGTH * GROUP_INDEX / C
D1 = 2 * math.pi / ROUND_TRIP  # free spectral range, rad/s


def make_ring(
    *, beta2, beta3=0.0, raman=None, quality_factor=2e6
) -> tuple[kx.Resonator, float, float]:
    r"""A critically coupled ring, its $\alpha_\mathrm{tot}$ and its $\kappa$.

    $\kappa_0=\omega_0/Q_i$ gives the intrinsic power loss $\alpha=\kappa_0
    n_g/c$ per metre and, critically coupled, $\theta=\alpha L$, so
    $\alpha_\mathrm{tot}=\alpha L$ and $\kappa=2\alpha_\mathrm{tot}/t_R$.
    """
    alpha = 2 * math.pi * CARRIER / quality_factor * GROUP_INDEX / C
    theta = alpha * LENGTH
    waveguide = kx.Waveguide(
        dispersion=[beta2, beta3],
        gamma=1.0,
        alpha=alpha,
        raman=raman,
        shock_time=0.0,
        carrier_frequency=CARRIER,
    )
    ring = kx.Resonator(
        waveguide=waveguide, length=LENGTH, coupling=theta, group_index=GROUP_INDEX
    )
    return ring, theta, 2 * theta / ROUND_TRIP


def normalised_dispersion(beta2: float, kappa: float) -> float:
    r"""$d_2=D_2/\kappa$ with $D_2=-L\beta_2D_1^2/t_R$."""
    return -LENGTH * beta2 * D1**2 / ROUND_TRIP / kappa


def pump_of(ring, grid, zeta0, f2):
    """The pump with normalised detuning $\\zeta_0$ and pump $f^2$."""
    return kx.Pump.from_normalised(
        ring, grid, normalised_pump=math.sqrt(f2), normalised_detuning=zeta0
    )


@pytest.fixture(scope="session")
def lle():
    """The ring constructor and its constants, as one namespace."""
    return SimpleNamespace(
        make_ring=make_ring,
        normalised_dispersion=normalised_dispersion,
        pump_of=pump_of,
        round_trip=ROUND_TRIP,
        length=LENGTH,
        d1=D1,
        wavelength=WAVELENGTH,
    )
