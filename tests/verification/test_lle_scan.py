r"""Soliton formation in a detuning scan from noise, against Newton and the limit.

Case: the ring of the conftest with $\beta_2=-3000$ ps$^2$/km
($d_2=D_2/\kappa=0.718$), $N=128$ modes and $f^2=12$, scanned from
$\zeta_0=-2$ at 20 photon lifetimes per unit of $\zeta_0$. The window holds
about one soliton, so the noise realisation sets the count and the tests assert
on a majority of the four keys, not on one. The soliton dies where the scan
leaves the existence range of a soliton on a flat background,
$\zeta_0\le\pi^2f^2/8$.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kerrax as kx

BETA2 = -3000e-27
N_MODES = 128
F2 = 12.0
KEYS = range(4)
MAJORITY = 3  # of 4 keys
PER_UNIT = 20.0  # photon lifetimes per unit of zeta_0
RTOL = 1e-6
OPTIONS = kx.SolverOptions(rtol=RTOL)


@pytest.fixture(scope="module")
def setup(lle):
    ring, _, kappa = lle.make_ring(beta2=BETA2)
    grid = ring.grid(N_MODES)
    power = lle.pump_of(ring, grid, 0.0, F2).power
    return ring, grid, power, kappa


def count_solitons(field) -> int:
    """Pulses of the intracavity power above half of its maximum."""
    p = np.abs(np.asarray(field)) ** 2
    peak = (p >= np.roll(p, 1)) & (p > np.roll(p, -1))
    return int(np.sum(peak & (p > 0.5 * p.max())))


def scan_run(setup, key, zeta_end, hold, t_snapshots):
    """Scan $\\zeta_0$ from -2 to ``zeta_end``, hold ``hold`` lifetimes, from noise."""
    ring, grid, power, kappa = setup
    life = 1 / kappa  # photon lifetime, s
    t_ramp = (zeta_end + 2.0) * PER_UNIT * life
    knots = [0.0, t_ramp] + ([t_ramp + hold * life] if hold else [])
    zetas = [-2.0, zeta_end] + ([zeta_end] if hold else [])
    scan = kx.DetuningScan(
        t=jnp.array(knots), detuning=jnp.array(zetas) * kappa / 2
    )  # zeta_0 = 2 (omega_0 - omega_p) / kappa
    noise = kx.vacuum_noise(ring, grid, key=jax.random.key(key))
    t = jnp.linspace(0.0, knots[-1], t_snapshots)
    return kx.evolve(
        noise,
        ring,
        grid,
        pump=kx.Pump(power=power, detuning=scan),
        t=t,
        options=OPTIONS,
    )


@pytest.fixture(scope="module")
def held(setup):
    """Per key: the field after holding at $\\zeta_0=10$, and the Newton state there."""
    ring, grid, power, _ = setup
    pump = kx.Pump(power=power, detuning=setup[3] * 10.0 / 2)
    run = jax.jit(lambda key: scan_run(setup, key, 10.0, 20.0, 14))
    out = []
    for key in KEYS:
        result = run(key)
        field = result.field[-1]
        newton = kx.steady_state(
            field, ring, grid, pump=pump, options=kx.SteadyStateOptions(throw=False)
        )
        out.append((result, newton))
    return out


def test_lv01_scan_from_noise_matches_newton(held):
    r"""One soliton in most keys, and its comb and transmission are Newton's.

    Law: the adaptive stepper's global error is proportional to rtol (class A).
    Measured at rtol $10^{-6}$ after a 20-lifetime hold, the same for every key
    (the soliton is unique up to translation): relative $\ell_2$ distance of the
    line powers $1.22\,\mathrm{rtol}$ (the sum of the comb power
    $0.51\,\mathrm{rtol}$) and transmission $0.44\,\mathrm{rtol}$. At rtol
    $10^{-5}$ they were $0.97$, $0.34$ and $0.29\,\mathrm{rtol}$, so the
    constant does not grow with the tolerance. Tolerance: measured $\times3$.
    The hold leaves $e^{-20}$ of the transient, far below both.
    """
    comb_tolerance = 3 * 1.22 * RTOL
    transmission_tolerance = 3 * 0.44 * RTOL
    one_soliton = 0
    for result, newton in held:
        assert bool(result.success)
        assert bool(newton.success)
        if count_solitons(result.field[-1]) != 1:
            continue
        one_soliton += 1
        comb = np.asarray(result.comb_power[-1])
        reference = np.asarray(newton.comb_power)
        assert (
            np.linalg.norm(comb - reference) / np.linalg.norm(reference)
            < comb_tolerance
        )
        assert (
            abs(float(result.transmission[-1]) - float(newton.transmission))
            < transmission_tolerance
        )
    # measured 4 of 4 keys (5 of 5 on keys 0-4)
    assert one_soliton >= MAJORITY


@pytest.fixture(scope="module")
def to_eighteen(setup):
    """Per key: the scan to $\\zeta_0=18$, one snapshot per photon lifetime."""
    zeta_end = 18.0
    n_snap = round((zeta_end + 2.0) * PER_UNIT) + 1
    run = jax.jit(lambda key: scan_run(setup, key, zeta_end, 0.0, n_snap))
    zeta = np.linspace(-2.0, zeta_end, n_snap)
    return [(run(key), zeta) for key in KEYS]


def test_lv02_soliton_dies_at_the_existence_limit(to_eighteen):
    r"""The soliton persists to $\pi^2f^2/8$ plus a scan lag, and its loss steps $T$.

    The soliton is present while the peak power is more than 8 times the mean
    (about 12 to 14 on the soliton, 1 on the flat state; the drop from 13 to 5
    takes under 0.1 in $\zeta_0$, so any threshold between gives the same end).
    Law: the end lies after the limit by a lag proportional to the scan speed
    (class M). Measured $+0.20$ to $+0.25$ at 20 lifetimes per unit, with a
    sampling of 0.05 in $\zeta_0$ (one snapshot per lifetime); tolerance
    $3\times0.25=0.75$. The count of pulses does not increase on the soliton
    plateau, and the transmission steps up by $0.18$ when the soliton is lost;
    the test asks for a third of that step.
    """
    limit = math.pi**2 * F2 / 8
    good = 0
    for result, zeta in to_eighteen:
        assert bool(result.success)
        power = np.abs(np.asarray(result.field)) ** 2
        ratio = power.max(axis=1) / power.mean(axis=1)
        alive = np.where((ratio > 8.0) & (zeta > 5.0))[0]
        if alive.size == 0:  # no soliton ever: the key is not good
            continue
        last = alive[-1]
        counts = np.array([count_solitons(f) for f in result.field])
        plateau = counts[(zeta >= 8.0) & (np.arange(len(zeta)) <= last)]
        transmission = np.asarray(result.transmission)
        later = min(last + 4, len(transmission) - 1)  # 0.2 later in zeta_0, clipped
        step = transmission[later] - transmission[last]
        lag = zeta[last] - limit
        if (
            0.0 <= lag <= 3 * 0.25
            and np.all(np.diff(plateau) <= 0)
            and plateau.size > 0
            and plateau[-1] >= 1
            and step > 0.18 / 3
        ):
            good += 1
    assert good >= MAJORITY
