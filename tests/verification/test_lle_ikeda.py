r"""The mean-field approximation: the Ikeda round-trip map against the Newton soliton.

The Ikeda map propagates the field once around the ring with the GNLSE solver
(`propagate`) and couples it to the bus,

$$E_{n+1}=\sqrt\theta\,E_\mathrm{in}+\sqrt{1-\theta}\,e^{-i\delta_0}\,
\mathcal P_L[E_n].$$

The mean-field LLE is its limit as the round-trip loss $\alpha_\mathrm{tot}\to0$
at fixed normalised parameters, so the relative difference of the comb powers
must vanish in proportion to $\alpha_\mathrm{tot}$.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

import kerrax as kx

N_MODES = 128
BETA2 = -3000e-27
ZETA0, F2 = 10.0, 20.0
STEPS = 4  # RK4IP steps per round trip; doubling them changes the result by 0.5 %
QUALITY_FACTORS = (8e5, 4e5, 2e5)  # alpha_tot = 6.7e-3, 1.3e-2, 2.7e-2


def ikeda_comb_power(lle, quality_factor):
    """Comb power after $30/\\alpha_\\mathrm{tot}$ round trips, and the Newton one."""
    ring, theta, _ = lle.make_ring(beta2=BETA2, quality_factor=quality_factor)
    grid = ring.grid(N_MODES)
    pump = lle.pump_of(ring, grid, ZETA0, F2)
    newton = kx.steady_state(kx.soliton_ansatz(ring, grid, pump), ring, grid, pump=pump)
    assert bool(newton.success)
    alpha_tot = theta  # critical coupling: (alpha L + theta) / 2 with theta = alpha L
    schedule = kx.StepSchedule(
        fractions=jnp.full((1, STEPS), 1 / STEPS),
        accepted=jnp.array([STEPS]),
        rejected=jnp.array([0]),
    )
    options = kx.SolverOptions(max_steps=STEPS)
    drive = math.sqrt(theta * float(pump.power))
    phase = np.exp(
        -1j * ZETA0 * alpha_tot
    )  # exp(-i delta_0), delta_0 = zeta_0 alpha_tot
    transmit = math.sqrt(1 - theta)

    def round_trip(field, _):
        around = kx.propagate(
            field,
            ring.waveguide,
            grid,
            z=lle.length,
            options=options,
            schedule=schedule,
        ).envelope[-1]
        return drive + transmit * phase * around, None

    n_round_trips = int(30 / alpha_tot)
    final, _ = jax.jit(
        lambda f: jax.lax.scan(round_trip, f, None, length=n_round_trips)
    )(newton.field)

    def comb(field):
        # power in the lines other than the pumped one
        return float(jnp.sum(jnp.abs(jnp.fft.ifft(field)[1:]) ** 2))

    return alpha_tot, comb(final) / comb(newton.field) - 1


def test_lv07_ikeda_map_converges_to_the_mean_field(lle):
    r"""The Ikeda-minus-mean-field comb power is $O(\alpha_\mathrm{tot})$.

    Law: the mean-field error is first order in the round-trip loss (class O).
    Measured $|\Delta C|/C/\alpha_\mathrm{tot}=0.466,0.480,0.506$ at
    $\alpha_\mathrm{tot}=6.7\times10^{-3}$, $1.34\times10^{-2}$ and
    $2.67\times10^{-2}$ and a log-log slope of $1.06$. The ratio is bounded by
    $3\times0.506=1.5$ and the slope lies in $1\pm3\times0.06=[0.82,1.18]$.
    """
    alphas, differences = zip(
        *(ikeda_comb_power(lle, q) for q in QUALITY_FACTORS), strict=True
    )
    ratios = np.abs(differences) / np.array(alphas)
    assert np.all(ratios < 3 * 0.506)
    slope = np.polyfit(np.log(alphas), np.log(np.abs(differences)), 1)[0]
    assert 1 - 3 * 0.06 < slope < 1 + 3 * 0.06
