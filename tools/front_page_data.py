r"""Render the front-page images and numbers of the documentation from kerrax runs.

Writes into ``docs/_static/front/``: the hero waterfall, the diagram cells (light
and dark SVG) and ``front.json``. The files are committed and the docs build
never runs this script. All physics comes from the ring and constants of
``examples/soliton_comb.py`` and the detuning scan of
``examples/soliton_steps.py``.

Run it with ``just front-page-data`` (CPU, a few minutes).
"""

import json
import math
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.figure
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc, Circle, FancyArrowPatch
from PIL import Image

import kerrax as kx

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "_static" / "front"
CELLS = OUT / "cells"
STYLES = ROOT / "docs" / "_mpl"
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "docs" / "_ext"))

# Scan of the hero: the example's, with more snapshots so the image is sharp.
LIFETIMES = 300
SNAPSHOTS_PER_LIFETIME = 4
ZETA_START, ZETA_END = -2.0, 3.5 * 2.0  # zeta_0 = 2 detuning / kappa, kappa units
PRNG_KEY = 0

# Inverse design: Adam on the scales of coupling and beta_2.
N_ITERATIONS = 20
LEARNING_RATE = 0.03
SHOWN_ITERATES = (0, 5, 10, 20)

# Hero image
WATERFALL_SIZE = (1440, 560)  # width, height in px
WATERFALL_MAX_BYTES = 250_000
GAMMA = 0.55  # compresses the soliton peaks so the modulation-instability ripple shows
NIGHT, LASER, LASER_LIT = "#0c0f0e", "#12a84a", "#2fc46a"

# Cell figures, in pt = px at 72 dpi, so the SVG viewBox is 400 x 320
CELL_W, CELL_H = 400, 320
THEMES = {
    "light": {
        "style": "kerrax.mplstyle",
        "ink": "#181a19",
        "muted": "#646966",
        "hair": "#cfd2cf",
        "trace": "#0a6e48",
        "ground": "#ebecea",
    },
    "dark": {
        "style": "kerrax-dark.mplstyle",
        "ink": "#e8ebe9",
        "muted": "#949a96",
        "hair": "#2c312e",
        "trace": "#2fc46a",
        "ground": "#151817",
    },
}
MU_SHOWN = 60  # comb lines shown on each side of the pump


def stage(name: str, start: float) -> None:
    """Print the wall time of one stage."""
    print(f"[{time.perf_counter() - start:7.1f} s] {name}", flush=True)


def trace_colormap(theme: str) -> LinearSegmentedColormap:
    """The ``kerrax_trace`` colormap: ground to the trace colour of the theme."""
    t = THEMES[theme]
    return LinearSegmentedColormap.from_list(
        f"kerrax_trace_{theme}", [t["ground"], t["trace"]]
    )


def count_solitons(power: np.ndarray, floor: float = 2.0) -> int:
    """The pulses of the intracavity power on the periodic window.

    The same rule as ``examples/soliton_steps.py``: a local maximum above
    ``floor`` times the mean power.
    """
    above = power > floor * power.mean()
    peak = (power >= np.roll(power, 1)) & (power > np.roll(power, -1))
    return int(np.sum(above & peak))


def run_scan(ring, grid, pump, kappa):
    """The detuning scan from vacuum noise, as in ``examples/soliton_steps.py``."""
    duration = LIFETIMES / kappa
    scan = kx.DetuningScan(
        t=jnp.array([0.0, duration]),
        detuning=jnp.array([ZETA_START * kappa / 2, ZETA_END * kappa / 2]),
    )
    n_snap = LIFETIMES * SNAPSHOTS_PER_LIFETIME
    return kx.evolve(
        kx.vacuum_noise(ring, grid, key=jax.random.key(PRNG_KEY)),
        ring,
        grid,
        pump=kx.Pump(power=pump.power, detuning=scan),
        t=jnp.linspace(0.0, duration, n_snap + 1),
    )


def render_waterfall(power: np.ndarray, path: Path) -> int:
    """Write the hero image; returns its size in bytes.

    ``power`` is ``(snapshots, N)``. Slow time runs along x, the angle along y.
    The intensity is normalised to a high percentile, gamma-compressed and
    mapped night -> laser -> laser-lit; the image is resampled with Lanczos.
    """
    cmap = LinearSegmentedColormap.from_list(
        "kerrax_hero", [(0.0, NIGHT), (0.55, LASER), (1.0, LASER_LIT)]
    )
    p = power / np.percentile(power, 99.9)
    rgb = cmap(np.clip(p, 0.0, 1.0) ** GAMMA)[..., :3]  # (snap, N, 3)
    img = (rgb.transpose(1, 0, 2)[::-1] * 255).round().astype(np.uint8)  # y up
    image = Image.fromarray(img).resize(WATERFALL_SIZE, Image.Resampling.LANCZOS)
    size = 0
    for quality in range(92, 20, -4):
        image.save(path, "WEBP", quality=quality, method=6)
        size = path.stat().st_size
        if size < WATERFALL_MAX_BYTES:
            break
    return size


def new_cell(theme: str):
    """A transparent 400 x 320 figure and axes in the theme's style."""
    t = THEMES[theme]
    ctx = mpl.rc_context(fname=str(STYLES / t["style"]))
    ctx.__enter__()
    fig = mpl.figure.Figure(figsize=(CELL_W / 72, CELL_H / 72))
    ax = fig.add_axes((0.11, 0.13, 0.85, 0.80))
    return fig, ax, ctx


def save_cell(fig, ctx, name: str, theme: str) -> None:
    """Write a cell SVG without the date, so reruns give the same bytes."""
    fig.savefig(
        CELLS / f"{name}-{theme}.svg",
        format="svg",
        metadata={"Date": None, "Creator": "kerrax"},
    )
    ctx.__exit__(None, None, None)


def shift(mu: np.ndarray, *arrays: np.ndarray):
    """Sort the spectrum arrays from FFT order to increasing mode number."""
    order = np.argsort(mu)
    return (mu[order], *(a[order] for a in arrays))


DASH = (0, (4, 3))


def cell_comb_spectrum(ax, t, d):
    """Comb lines as stems, the pump line in ink."""
    mu, line_db = d["mu"], d["line_db"]
    side = (np.abs(mu) <= MU_SHOWN) & (mu != 0)
    ax.vlines(mu[side], -100, line_db[side], color=t["trace"], lw=0.9)
    ax.vlines(0, -100, line_db[mu == 0], color=t["ink"], lw=1.6)
    ax.set_xlim(-MU_SHOWN, MU_SHOWN)
    ax.set_ylim(-100, 3)


def cell_soliton(ax, t, d):
    """Intracavity power against angle, the background dashed."""
    ax.plot(d["theta"], d["power_theta"] * 1e3, color=t["trace"])
    ax.axhline(d["background"] * 1e3, color=t["ink"], lw=0.8, ls=DASH)
    ax.set_xlim(-math.pi, math.pi)
    ax.set_xticks([-math.pi, 0, math.pi], ["$-\\pi$", "0", "$\\pi$"])
    ax.set_ylim(bottom=0)


def cell_ring(ax, t, d):  # noqa: ARG001
    """The ring and its bus waveguide, one arc for the circulating pulse."""
    ax.grid(False)
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.55, 1.2)
    ax.add_patch(Circle((0, 0.15), 1.0, fill=False, ec=t["ink"], lw=1.1))
    ax.add_patch(Circle((0, 0.15), 0.84, fill=False, ec=t["ink"], lw=1.1))
    ax.add_patch(
        Arc((0, 0.15), 1.84, 1.84, theta1=55, theta2=125, ec=t["trace"], lw=3.2)
    )
    for y in (-1.2, -1.04):  # the two edges of the bus waveguide
        ax.plot([-1.4, 1.4], [y, y], color=t["ink"], lw=1.1)
    for x0, x1, color in ((-1.25, -0.7, t["trace"]), (0.7, 1.25, t["muted"])):
        arrow = FancyArrowPatch(
            (x0, -1.12), (x1, -1.12), arrowstyle="-|>", mutation_scale=7, color=color
        )
        ax.add_patch(arrow)


def cell_dispersion(ax, t, d):
    """Integrated dispersion of the ring, line and mode markers."""
    ax.axhline(0, color=t["ink"], lw=0.8, ls=DASH)
    ax.plot(d["dint_mu"], d["dint"], color=t["trace"], lw=0.9)
    ax.plot(d["dint_mu"], d["dint"], "o", color=t["trace"], ms=2.2, mew=0)
    ax.set_xlim(-30, 30)
    inside = d["dint"][np.abs(d["dint_mu"]) <= 30]
    ax.set_ylim(min(inside.min(), 0) * 1.1, inside.max() * 1.1)


def cell_sensitivity(ax, t, d):
    """Derivative of each comb line with respect to the dispersion."""
    ax.axhline(0, color=t["ink"], lw=0.8, ls=DASH)
    ax.vlines(d["sens_mu"], 0, d["sens"], color=t["trace"], lw=0.9)
    ax.plot(d["sens_mu"], d["sens"], "o", color=t["trace"], ms=1.8, mew=0)
    ax.set_xlim(-MU_SHOWN, MU_SHOWN)


def cell_detuning_scan(ax, t, d):
    """Intracavity mean power against the detuning of the scan."""
    ax.plot(d["zeta"], d["mean_power"] * 1e3, color=t["trace"], lw=0.9)
    ax.set_xlim(ZETA_START, ZETA_END)
    ax.set_ylim(bottom=0)


def cell_inverse_design(ax, t, d):
    """Comb envelope at a few iterates, faint grey to the trace colour."""
    greys = [t["hair"], t["muted"], t["ink"]]
    last = len(d["iterates"]) - 1
    for k, env in enumerate(d["iterates"]):
        final = k == last
        ax.plot(
            d["mu"],
            env,
            color=t["trace"] if final else greys[min(k, len(greys) - 1)],
            lw=1.3 if final else 0.9,
            zorder=3 if final else 2,
        )
    ax.set_xlim(-MU_SHOWN, MU_SHOWN)
    ax.set_ylim(-120, 0)


def cell_loss(ax, t, d):
    """The objective against the iteration, the shown iterates marked."""
    it = np.arange(len(d["objective"]))
    ax.plot(it, d["objective"], color=t["trace"])
    shown = [k for k in SHOWN_ITERATES if k < len(it)]
    ax.plot(it[shown], d["objective"][shown], "o", color=t["trace"], ms=3, mew=0)
    ax.set_xlim(0, it[-1])


CELL_DRAWERS = {
    "comb-spectrum": cell_comb_spectrum,
    "soliton": cell_soliton,
    "ring": cell_ring,
    "dispersion": cell_dispersion,
    "sensitivity": cell_sensitivity,
    "detuning-scan": cell_detuning_scan,
    "inverse-design": cell_inverse_design,
    "loss": cell_loss,
}

CAPTIONS = {
    "comb-spectrum": (
        "Comb lines of the steady soliton, in dB below the strongest; "
        "the pump line in ink."
    ),
    "soliton": "Intracavity power against angle: one soliton on its dashed background.",
    "ring": "A ring with its bus waveguide; the arc is the pulse circulating in it.",
    "dispersion": (
        "Integrated dispersion $D_\\mathrm{int}(\\mu)$ in MHz of the ring, "
        "$\\beta_2=-60\\ \\mathrm{ps}^2/\\mathrm{km}$."
    ),
    "sensitivity": (
        "$\\partial P_\\mu/\\partial\\beta_2$ of each comb line, through the "
        "steady state by implicit differentiation."
    ),
    "detuning-scan": (
        "Mean intracavity power against $\\zeta_0$ while the laser sweeps "
        "across the resonance: the soliton steps."
    ),
    "inverse-design": (
        "Comb envelope at iterates of a gradient ascent on coupling and "
        "$\\beta_2$, from faint to strong."
    ),
    "loss": "Converted comb power $C$ at each iteration of that ascent.",
}


def draw_cells(theme: str, d: dict) -> None:
    """Draw the eight cells of one theme from the computed data ``d``."""
    for name, draw in CELL_DRAWERS.items():
        fig, ax, ctx = new_cell(theme)
        draw(ax, THEMES[theme], d)
        save_cell(fig, ctx, name, theme)


def soliton_data(grid, params, state) -> dict:
    """Spectrum, profile and integrated dispersion of the steady soliton."""
    mu, lines = shift(np.asarray(state.mode_index), np.asarray(state.mode_power))
    power_theta = np.abs(np.asarray(state.field)) ** 2  # time order, pulse centred
    dint_mu, dint = shift(params.mode_index, np.asarray(params.integrated_dispersion))
    return {
        "mu": mu,
        "line_db": 10 * np.log10(np.maximum(lines, 1e-300) / lines.max()),
        "theta": 2 * math.pi * grid.time / grid.time_window,
        "power_theta": power_theta,
        "background": float(np.median(power_theta)),
        "dint_mu": dint_mu,
        "dint": dint / (2 * math.pi * 1e6),  # MHz
    }


def sensitivity_data(ring, grid, pump, state) -> dict:
    """The derivative of every comb line power with respect to beta_2."""

    def line_power(b2):
        wg = ring.waveguide.replace(dispersion=ring.waveguide.dispersion.at[0].set(b2))
        res = ring.replace(waveguide=wg)
        return kx.steady_state(state, res, grid, pump=pump).mode_power

    jac = np.asarray(jax.jacfwd(line_power)(ring.waveguide.dispersion[0]))
    mu, sens = shift(np.asarray(state.mode_index), jac)
    # W per (s^2/m) to mW per (ps^2/km): 1 ps^2/km = 1e-27 s^2/m
    return {"sens_mu": mu, "sens": sens * 1e-27 * 1e3}


def inverse_design_data(ring, grid, pump, state) -> dict:
    """Adam ascent of the converted comb power over the coupling and beta_2.

    The two parameters are scales of the ring's coupling and dispersion; each
    iterate is a steady state warm-started from the previous one.
    """

    def solve(s0, p):
        wg = ring.waveguide.replace(dispersion=ring.waveguide.dispersion * p[1])
        r = ring.replace(waveguide=wg, coupling=ring.coupling * p[0])
        return kx.steady_state(s0, r, grid, pump=pump)

    def converted(p, s0):
        return jnp.sum(solve(s0, p).comb_power[1:]) / pump.power

    value_and_grad = jax.jit(jax.value_and_grad(converted))
    beta1, beta2, eps = 0.9, 0.999, 1e-12
    p, s = jnp.ones(2), state
    m, v = jnp.zeros(2), jnp.zeros(2)
    objective, iterates = [], []
    for i in range(N_ITERATIONS + 1):
        value, g = value_and_grad(p, s)
        objective.append(float(value))
        if i in SHOWN_ITERATES:
            comb = np.asarray(s.comb_power) / float(pump.power)
            db = 10 * np.log10(np.maximum(comb, 1e-300))
            iterates.append(shift(np.asarray(s.mode_index), db)[1])
        if i == N_ITERATIONS:
            break
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        mhat = m / (1 - beta1 ** (i + 1))
        vhat = v / (1 - beta2 ** (i + 1))
        p = p + LEARNING_RATE * mhat / (jnp.sqrt(vhat) + eps)
        s = solve(s, p)
        if not bool(s.success):
            msg = f"steady state lost at iteration {i + 1}"
            raise RuntimeError(msg)
    return {
        "objective": np.array(objective),
        "iterates": iterates,
        "scales": (float(p[0]), float(p[1])),
    }


def main() -> None:
    """Compute the data, write the images and ``front.json``."""
    start = time.perf_counter()
    from kerrax_figures import register_fonts
    from soliton_comb import F2, N_MODES, ZETA0, docs_ring

    register_fonts()

    for theme in THEMES:
        mpl.colormaps.register(
            trace_colormap(theme), name=f"kerrax_trace_{theme}", force=True
        )
    CELLS.mkdir(parents=True, exist_ok=True)
    ring = docs_ring()
    grid = ring.grid(N_MODES)
    params = ring.coupled_mode_parameters(grid)
    kappa = float(params.linewidth)  # rad/s
    pump = kx.Pump.from_normalised(
        ring, grid, normalised_pump=math.sqrt(F2), normalised_detuning=ZETA0
    )

    t0 = time.perf_counter()
    state = kx.steady_state(kx.soliton_ansatz(ring, grid, pump), ring, grid, pump=pump)
    d = soliton_data(grid, params, state)
    stage("steady soliton", t0)

    t0 = time.perf_counter()
    d |= sensitivity_data(ring, grid, pump, state)
    stage("sensitivity, forward-mode implicit derivative", t0)

    t0 = time.perf_counter()
    d |= inverse_design_data(ring, grid, pump, state)
    obj = d["objective"]
    stage(
        f"inverse design, C {obj[0]:.5f} -> {obj[-1]:.5f} "
        f"(coupling x{d['scales'][0]:.3f}, beta_2 x{d['scales'][1]:.3f})",
        t0,
    )

    t0 = time.perf_counter()
    scan_pump = kx.Pump.from_normalised(
        ring, grid, normalised_pump=math.sqrt(F2), normalised_detuning=0.0
    )
    run = run_scan(ring, grid, scan_pump, kappa)
    if not bool(run.success):
        msg = "the detuning scan failed"
        raise RuntimeError(msg)
    power = np.abs(np.asarray(run.field)) ** 2  # (snapshots, N), fast time centred
    d["zeta"] = 2 * np.asarray(run.detuning) / kappa
    d["mean_power"] = power.mean(axis=1)
    solitons = count_solitons(power[-1])
    stage(f"detuning scan, {solitons} solitons at the end", t0)

    t0 = time.perf_counter()
    size = render_waterfall(power, OUT / "waterfall.webp")
    print(f"waterfall.webp: {size / 1e3:.0f} kB")
    for theme in THEMES:
        draw_cells(theme, d)
    front = {
        "D1_over_2pi_GHz": float(params.d1) / (2 * math.pi) / 1e9,
        "D2_over_2pi_kHz": float(params.d2) / (2 * math.pi) / 1e3,
        "kappa_over_2pi_MHz": kappa / (2 * math.pi) / 1e6,
        "f2": F2,
        "zeta0_range": [ZETA_START, ZETA_END],
        "solitons": solitons,
        "cells": CAPTIONS,
    }
    (OUT / "front.json").write_text(
        json.dumps(front, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    stage("images and front.json", t0)
    stage("total", start)


if __name__ == "__main__":
    main()
