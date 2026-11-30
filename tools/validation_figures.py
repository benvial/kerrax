r"""Render the validation figures and numbers of the documentation from kerrax runs.

Writes into ``docs/_static/validation/``: light and dark SVG figures and
``validation.json``, the measured value, reference and tolerance of every check
the validation pages quote. The files are committed and the docs build never
runs this script.

The cases are those of ``tests/verification``: the test modules are loaded from
their files, so their parameters and helpers are the ones the tests run, and the
tolerances below are copied from their assertions. Tests whose body is a loop
inside an assertion (the Newton, scan and Raman checks of the Lugiato-Lefever
tests) are repeated here step for step to keep the measured value, which the
test discards. ``just verify`` remains the gate; this script reports.

Run it with ``just validation-figures`` (CPU, a few minutes).
"""

import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.figure
import numpy as np

import kerrax as kx

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "_static" / "validation"
STYLES = ROOT / "docs" / "_mpl"
TESTS = ROOT / "tests" / "verification"
sys.path.insert(0, str(ROOT / "docs" / "_ext"))

THEMES = {
    "light": {
        "style": "kerrax.mplstyle",
        "ink": "#181a19",
        "muted": "#646966",
        "hair": "#cfd2cf",
        "trace": "#0a6e48",
    },
    "dark": {
        "style": "kerrax-dark.mplstyle",
        "ink": "#e8ebe9",
        "muted": "#949a96",
        "hair": "#2c312e",
        "trace": "#2fc46a",
    },
}
FIGSIZE = (5.6, 3.0)  # inches; the SVG is 403 x 216 pt, shown at 540 px
DASH = (0, (4, 3))


def stage(name: str, start: float) -> None:
    """Print the wall time of one stage."""
    print(f"[{time.perf_counter() - start:7.1f} s] {name}", flush=True)


def load(name: str):
    """Import a file of ``tests/verification`` as a module, helpers and constants."""
    spec = importlib.util.spec_from_file_location(f"verif_{name}", TESTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check(name, reference, measured, tolerance, test, **extra) -> dict:
    """One row of a validation table; ``test`` names the verification test."""
    return {
        "name": name,
        "reference": reference,
        "measured": measured,
        "tolerance": tolerance,
        "test": test,
        **extra,
    }


def shift(mu: np.ndarray, *arrays: np.ndarray):
    """Sort spectrum arrays from FFT order to increasing mode number."""
    order = np.argsort(mu)
    return (mu[order], *(a[order] for a in arrays))


# --- figure plumbing ----------------------------------------------------------


def render(name: str, draw, data: dict) -> None:
    """Draw ``name`` in both themes into ``docs/_static/validation``."""
    for theme, t in THEMES.items():
        with mpl.rc_context(fname=str(STYLES / t["style"])):
            fig = mpl.figure.Figure(figsize=FIGSIZE, layout="constrained")
            draw(fig, t, data)
            fig.savefig(
                OUT / f"{name}-{theme}.svg",
                format="svg",
                metadata={"Date": None, "Creator": "kerrax"},
            )


# --- Dudley supercontinuum ----------------------------------------------------


def dudley_data() -> dict:  # noqa: PLR0915
    """Run the benchmark case and every check of ``test_dudley.py``."""
    td = load("test_dudley")
    grid, omega0 = td.GRID, td.OMEGA0
    reference = td.run("rk4ip", 1e-8, td.SNAPSHOTS)
    loose = td.run("rk4ip", 1e-7, td.SNAPSHOTS)
    split = td.run("split_step", 1e-5, td.SNAPSHOTS[:1])
    ref_end = np.asarray(reference.envelope[-1])
    rows = []

    rows.append(
        check(
            "RK4IP at rtol 1e-7, power spectrum, relative L2",
            "RK4IP at rtol 1e-8",
            td.rel2(np.asarray(loose.envelope[-1]), ref_end),
            1e-3,
            "test_rk4ip_at_loose_tolerance_agrees_with_reference",
            unit="",
        )
    )
    db = td.smoothed_db_difference(grid, np.asarray(loose.envelope[-1]), ref_end)
    rows.append(
        check(
            "RK4IP at rtol 1e-7, smoothed spectrum above -40 dB, largest difference",
            "RK4IP at rtol 1e-8",
            db,
            0.03,
            "test_rk4ip_at_loose_tolerance_agrees_with_reference",
            unit="dB",
        )
    )
    rows.append(
        check(
            "split step at rtol 1e-5, power spectrum at 5 cm, relative L2",
            "RK4IP at rtol 1e-8",
            td.rel2(np.asarray(split.envelope[0]), np.asarray(reference.envelope[0])),
            2.5e-3,
            "test_split_step_at_loose_tolerance_agrees_with_reference",
            unit="",
        )
    )
    n0 = td.photon_number(grid, td.A0)
    for res, rtol in ((reference, 1e-8), (loose, 1e-7)):
        worst = max(
            abs(td.photon_number(grid, np.asarray(f)) / n0 - 1) for f in res.envelope
        )
        rows.append(
            check(
                f"photon number drift at rtol {rtol:.0e}, worst of 5, 10 and 15 cm",
                "the input photon number",
                worst,
                150 * rtol,
                "test_photon_number_is_conserved_at_every_snapshot",
                unit="",
            )
        )
    for index, blue, red, label in (
        (0, 523.0, 1202.7, "5 cm"),
        (2, 496.7, 1286.5, "15 cm"),
    ):
        got_blue, got_red = td.edges_nm(grid, reference.envelope[index])
        for side, got, ref in (("blue", got_blue, blue), ("red", got_red, red)):
            rows.append(
                check(
                    f"-30 dB {side} edge at {label}",
                    ref,
                    float(got),
                    2.0,
                    "test_minus_30_db_edges_match_an_independent_implementation",
                    unit="nm",
                    absolute=True,
                )
            )
    s = td.spectrum(ref_end)
    lam = 2 * np.pi * td.C0 / (omega0 + grid.offset_omega) * 1e9
    window = (lam > 550) & (lam < 750)
    peak = float(lam[window][np.argmax(s[window])])
    rows.append(
        check(
            "dispersive wave peak in the phase-matched band",
            "613 to 684 nm",
            peak,
            None,
            "test_dispersive_wave_sits_in_the_phase_matched_band",
            unit="nm",
            band=[613.0, 684.0],
        )
    )
    below = (omega0 + grid.offset_omega) <= 0
    level = float(10 * np.log10(s[below].max() / s.max()))
    rows.append(
        check(
            "highest bin at non-physical frequencies, relative to the peak",
            "no content (round-off only)",
            level,
            -200.0,
            "test_nothing_grows_at_non_physical_frequencies",
            unit="dB",
            upper=True,
        )
    )

    # Taylor remainder of the band energy, the body of the test (same operations).
    grid5, a5, x5 = td.GRID5, td.A5, td.X5
    opts = kx.SolverOptions(rtol=1e-6, max_steps=td.STEPS5)
    frozen = kx.propagate(
        a5, td.waveguide5(x5), grid5, z=td.LENGTH5, options=opts
    ).schedule
    rng = np.random.default_rng(1)
    win = np.exp(-((grid5.time / (3 * td.T0)) ** 2))
    v_env = jnp.asarray(
        (rng.standard_normal(grid5.n_points) + 1j * rng.standard_normal(grid5.n_points))
        * win
    )
    scales = {
        "gamma": 0.11,
        "beta2": abs(td.BETAS[0]),
        "beta3": abs(td.BETAS[1]),
        "alpha": 1.0 / td.LENGTH5,
        "envelope": float(jnp.linalg.norm(a5) / jnp.linalg.norm(v_env)),
        "length": td.LENGTH5,
    }
    signs = rng.choice([-1.0, 1.0], size=6)
    direction = {
        k: jnp.asarray(sign * scales[k]) for k, sign in zip(x5, signs, strict=True)
    }
    direction["envelope"] = v_env * scales["envelope"] * signs[4]
    j = jax.jit(lambda x: td.objective5(x, frozen))
    g = jax.jit(jax.grad(lambda x: td.objective5(x, frozen)))(x5)
    dot = sum(float(jnp.sum(jnp.real(g[k] * direction[k]))) for k in x5)
    j0 = float(j(x5))
    eps = 6e-5 * 2.0 ** -np.arange(5)
    remainder = []
    for e in eps:
        x = jax.tree_util.tree_map(lambda a, d, e=e: a + e * d, x5, direction)
        remainder.append(abs(float(j(x)) - j0 - e * dot))
    remainder = np.array(remainder)
    slopes = np.log2(remainder[:-1] / remainder[1:])
    rows.append(
        check(
            "Taylor remainder of a band energy through the fission, slopes",
            2.0,
            [float(slopes.min()), float(slopes.max())],
            None,
            "test_taylor_remainder_of_band_energy_has_slope_two",
            unit="",
            band=[1.9, 2.1],
        )
    )

    # Convergence in rtol against the rtol 1e-8 run, at 15 cm.
    rtols = [1e-5, 1e-6, 1e-7]
    errs = []
    for rtol in rtols:
        res = loose if rtol == 1e-7 else td.run("rk4ip", rtol, td.SNAPSHOTS)
        errs.append(td.rel2(np.asarray(res.envelope[-1]), ref_end))

    # Spectrum and smoothed difference for the figure.
    w = omega0 + grid.offset_omega
    keep = w > 0
    wavelength = 2 * np.pi * td.C0 / w[keep] * 1e9
    order = np.argsort(wavelength)
    spec_db = 10 * np.log10(np.maximum(s[keep] / s.max(), 1e-30))
    width = 2 * np.pi * 1e12
    sa = td.smooth(td.spectrum(np.asarray(loose.envelope[-1])), grid, width)
    sb = td.smooth(td.spectrum(ref_end), grid, width)
    top = max(sa.max(), sb.max())
    la = 10 * np.log10(np.maximum(sa / top, 1e-30))
    lb = 10 * np.log10(np.maximum(sb / top, 1e-30))
    sel = np.maximum(la, lb) >= -40.0
    diff = np.where(sel, np.maximum(la, -40.0) - np.maximum(lb, -40.0), np.nan)
    if abs(np.nanmax(np.abs(diff)) - db) > 1e-9:
        msg = "the figure's smoothed difference departs from the helper's"
        raise RuntimeError(msg)
    return {
        "rows": rows,
        "wavelength": wavelength[order],
        "spec_db": spec_db[order],
        "diff_db": diff[keep][order],
        "eps": eps,
        "remainder": remainder,
        "slopes": slopes,
        "rtols": rtols,
        "rel2": errs,
        "steps": {
            "reference": int(reference.n_steps),
            "rtol_1e-7": int(loose.n_steps),
            "split_step_1e-5": int(split.n_steps),
        },
    }


def draw_dudley_spectrum(fig, t, d) -> None:
    """The 15 cm spectrum, and the difference of the loose run below it."""
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=(2, 1))
    lam = d["wavelength"]
    inside = (lam > 350) & (lam < 1700)
    top.plot(lam[inside], d["spec_db"][inside], color=t["trace"], lw=0.7)
    top.set_ylim(-80, 3)
    top.set_ylabel("power (dB)")
    bottom.plot(lam[inside], d["diff_db"][inside], color=t["ink"], lw=0.7)
    for sign in (1, -1):
        bottom.axhline(sign * 0.03, color=t["muted"], lw=0.7, ls=DASH)
    bottom.set_ylim(-0.045, 0.045)
    bottom.set_ylabel("difference (dB)")
    bottom.set_xlabel("wavelength (nm)")


def draw_dudley_convergence(fig, t, d) -> None:
    """Relative L2 difference of the spectrum against rtol, and the Taylor remainder."""
    left, right = fig.subplots(1, 2)
    rtols, rel2 = np.array(d["rtols"]), np.array(d["rel2"])
    left.loglog(rtols, rel2, "o-", color=t["trace"], ms=3)
    left.loglog(rtols, 1e-3 * np.ones_like(rtols), color=t["muted"], lw=0.7, ls=DASH)
    left.text(rtols[0], 1.2e-3, "tolerance at 1e-7", color=t["muted"], fontsize=6)
    left.set_xlabel("rtol")
    left.set_ylabel("relative L2 error of the spectrum")
    eps, r = np.array(d["eps"]), np.array(d["remainder"])
    right.loglog(eps, r, "o-", color=t["trace"], ms=3)
    guide = r[0] * (eps / eps[0]) ** 2
    right.loglog(eps, guide, color=t["muted"], lw=0.7, ls=DASH)
    right.text(eps[-1], guide[-1] * 3, "slope 2", color=t["muted"], fontsize=6)
    right.set_xlabel(r"step $\varepsilon$")
    right.set_ylabel("Taylor remainder")


# --- Raman self-frequency shift ----------------------------------------------


def raman_data() -> dict:
    """The three Gordon-integral cases and the long-soliton form."""
    tr = load("test_raman_shift")
    fs = tr.FS
    rows = []
    cases = [
        ("Blow-Wood, 200 fs", kx.DampedOscillator(), 200 * fs, 0.01, "blow_wood_200fs"),
        ("Lin-Agrawal, 200 fs", kx.LinAgrawal(), 200 * fs, 0.035, "lin_agrawal_200fs"),
        ("Blow-Wood, 500 fs", kx.DampedOscillator(), 500 * fs, 0.01, "blow_wood_500fs"),
    ]
    for label, response, t0, tol, ident in cases:
        rate = tr.measured_rate(response, t0)
        expected = tr.gordon_rate(response, t0)
        rows.append(
            check(
                f"{label}: rate of the spectral centroid",
                float(expected),
                float(rate),
                tol,
                f"test_centroid_shift_matches_gordon_integral[{ident}]",
                unit="rad/s per m",
                relative=float(rate / expected - 1),
            )
        )
    response = kx.DampedOscillator()
    t0 = 500 * fs
    linear = -8 * float(response.raman_time) * abs(tr.B2) / (15 * t0**4)
    rate = tr.measured_rate(response, t0)
    rows.append(
        check(
            "Blow-Wood, 500 fs: rate against the T_R form",
            float(linear),
            float(rate),
            0.01,
            "test_long_soliton_shift_reaches_the_raman_time_form",
            unit="rad/s per m",
            relative=float(rate / linear - 1),
        )
    )

    # The figure: the centroid along z for Blow-Wood at 200 fs, same operations
    # as measured_rate, and the error against the Gordon rate as T0 grows.
    t0 = 200 * fs
    ld = t0**2 / abs(tr.B2)
    p0 = abs(tr.B2) / (tr.GAMMA * t0**2)
    grid = kx.Grid(2**12, 60 * t0, 1550e-9)
    wg = kx.Waveguide(
        dispersion=jnp.asarray([tr.B2]), gamma=tr.GAMMA, raman=response, shock_time=0.0
    )
    a0 = kx.sech_pulse(grid, peak_power=p0, t0=t0)
    z = np.linspace(0.0, 4 * ld, 41)
    res = kx.propagate(
        a0, wg, grid, z=z, options=kx.SolverOptions(rtol=1e-8, max_steps=4096)
    )
    power = np.abs(np.asarray(res.spectrum)) ** 2
    centroid = power @ grid.offset_omega / power.sum(axis=1)
    sel = z >= ld
    slope = np.polyfit(z[sel], centroid[sel], 1)[0]
    if abs(slope / tr.measured_rate(response, t0) - 1) > 1e-9:
        msg = "the figure's centroid fit departs from measured_rate"
        raise RuntimeError(msg)

    widths = np.array([100, 150, 200, 300, 500, 800]) * fs
    errors = [
        abs(tr.measured_rate(response, w) / tr.gordon_rate(response, w) - 1)
        for w in widths
    ]
    return {
        "rows": rows,
        "z_over_ld": z / ld,
        "centroid_ghz": centroid / (2 * np.pi * 1e9),
        "fit_slope": float(slope),
        "gordon_slope": float(tr.gordon_rate(response, t0)),
        "ld": float(ld),
        "z": z,
        "t0_fs": widths / fs,
        "error": np.array(errors),
    }


def draw_raman_centroid(fig, t, d) -> None:
    """The centroid of the spectrum along z, with the fit and the Gordon slope."""
    ax = fig.subplots()
    z, c = d["z"], d["centroid_ghz"]
    ax.plot(z, c, color=t["trace"], lw=1.1)
    ld = d["ld"]
    zz = np.array([ld, 4 * ld])
    fit_end = np.interp(zz, z, c)
    gordon = fit_end[0] + d["gordon_slope"] * (zz - zz[0]) / (2 * np.pi * 1e9)
    ax.plot(zz, gordon, color=t["ink"], lw=0.8, ls=DASH)
    ax.set_xlabel("distance $z$ (m)")
    ax.set_ylabel("spectral centroid (GHz)")
    ax.text(
        zz[1],
        gordon[1],
        "Gordon rate",
        color=t["ink"],
        fontsize=6,
        ha="right",
        va="bottom",
    )


def draw_raman_error(fig, t, d) -> None:
    """Relative error of the rate against the Gordon integral, against $T_0$."""
    ax = fig.subplots()
    t0, e = d["t0_fs"], d["error"]
    ax.loglog(t0, e, "o-", color=t["trace"], ms=3)
    guide = e[-1] * (t0 / t0[-1]) ** -2
    ax.loglog(t0, guide, color=t["muted"], lw=0.7, ls=DASH)
    ax.text(t0[0], guide[0] * 0.55, r"$\propto T_0^{-2}$", color=t["muted"], fontsize=6)
    ax.axhline(0.01, color=t["ink"], lw=0.7, ls=DASH)
    ax.text(t0[-1], 0.0112, "tolerance 1 %", color=t["ink"], fontsize=6, ha="right")
    ax.set_xlabel("soliton width $T_0$ (fs)")
    ax.set_ylabel("relative error of the rate")


# --- solver laws --------------------------------------------------------------


def laws_data() -> dict:
    """The error and step power laws and the order ladder of the steppers."""
    tl = load("test_solver_laws")
    rows = []
    out = {"sweeps": {}, "ladders": {}}
    sweeps = [
        ("rk4ip", 10.0 ** -np.arange(5.0, 10.0), (0.9, 1.1), (-0.30, -0.20)),
        ("split_step", 10.0 ** -np.arange(4.0, 9.0), (0.6, 0.73), (-0.383, -0.283)),
    ]
    for method, rtols, err_band, step_band in sweeps:
        errors, steps = tl.sweep(method, rtols)
        err_exp = float(np.polyfit(np.log(rtols), np.log(errors), 1)[0])
        step_exp = float(np.polyfit(np.log(rtols), np.log(steps), 1)[0])
        if method == "rk4ip":
            bound = "70 rtol"
            worst = float(np.max(errors / rtols))
            limit = 70.0
            expected = 1.0
            expected_step = -0.25
        else:
            bound = "2.4 rtol^(2/3)"
            worst = float(np.max(errors / rtols ** (2 / 3)))
            limit = 2.4
            expected = 2 / 3
            expected_step = -1 / 3
        rows.append(
            check(
                f"{method}: exponent of the error in rtol",
                expected,
                err_exp,
                None,
                "test_error_and_step_count_follow_their_power_laws",
                unit="",
                band=list(err_band),
            )
        )
        rows.append(
            check(
                f"{method}: exponent of the step count in rtol",
                expected_step,
                step_exp,
                None,
                "test_error_and_step_count_follow_their_power_laws",
                unit="",
                band=list(step_band),
            )
        )
        rows.append(
            check(
                f"{method}: largest error over its bound ({bound}), five decades",
                "exact second-order soliton",
                worst,
                limit,
                "test_error_and_step_count_follow_their_power_laws",
                unit="",
            )
        )
        out["sweeps"][method] = {
            "rtols": rtols,
            "errors": errors,
            "steps": steps,
            "bound_scale": limit,
            "law_power": 1.0 if method == "rk4ip" else 2 / 3,
        }
    ladders = [
        ("rk4ip", 160 * 2 ** np.arange(5), 3.6, 4.2, 4.0),
        ("split_step", 40 * 2 ** np.arange(7), 1.95, 2.05, 2.0),
    ]
    z = np.pi / 2 * tl.LD
    exact = tl.A0 * np.exp(1j * np.pi / 4)
    for method, counts, lo, hi, order in ladders:
        errors = np.array(
            [tl.rel(tl.fixed_runner(method, int(n))(z), exact) for n in counts]
        )
        slopes = np.log2(errors[:-1] / errors[1:])
        rows.append(
            check(
                f"{method}: order of every successive pair of a fixed-step ladder",
                order,
                [float(slopes.min()), float(slopes.max())],
                None,
                "test_order_ladder_every_successive_pair",
                unit="",
                band=[lo, hi],
            )
        )
        out["ladders"][method] = {"counts": counts, "errors": errors, "order": order}
    out["rows"] = rows
    return out


def draw_laws_error(fig, t, d) -> None:
    """Error and step count against rtol for both controllers."""
    left, right = fig.subplots(1, 2)
    style = {"rk4ip": (t["trace"], "RK4IP"), "split_step": (t["ink"], "split step")}
    for method, s in d["sweeps"].items():
        colour, label = style[method]
        rtols = s["rtols"]
        left.loglog(rtols, s["errors"], "o-", color=colour, ms=3, label=label)
        left.loglog(
            rtols,
            s["bound_scale"] * rtols ** s["law_power"],
            color=t["muted"],
            lw=0.7,
            ls=DASH,
        )
        right.loglog(rtols, s["steps"], "o-", color=colour, ms=3, label=label)
    left.set_xlabel("rtol")
    left.set_ylabel("relative error")
    left.legend(fontsize=6, loc="upper left")
    right.set_xlabel("rtol")
    right.set_ylabel("accepted steps")


def draw_laws_ladder(fig, t, d) -> None:
    """Error against the number of fixed steps, with the order guide."""
    ax = fig.subplots()
    style = {
        "rk4ip": (t["trace"], "RK4IP, order 4"),
        "split_step": (t["ink"], "split step, order 2"),
    }
    for method, s in d["ladders"].items():
        colour, label = style[method]
        n, e = s["counts"], s["errors"]
        ax.loglog(n, e, "o-", color=colour, ms=3, label=label)
        guide = e[0] * (n / n[0]) ** -s["order"]
        ax.loglog(n, guide, color=t["muted"], lw=0.7, ls=DASH)
    ax.set_xlabel("fixed steps")
    ax.set_ylabel("relative error")
    ax.legend(fontsize=6, loc="lower left")


# --- Lugiato-Lefever resonators ----------------------------------------------


def lle_namespace():
    """The ring constructor and constants of the verification fixture."""
    conf = load("conftest")
    return SimpleNamespace(
        make_ring=conf.make_ring,
        normalised_dispersion=conf.normalised_dispersion,
        pump_of=conf.pump_of,
        round_trip=conf.ROUND_TRIP,
        length=conf.LENGTH,
        d1=conf.D1,
        wavelength=conf.WAVELENGTH,
    )


def lle_fold(tn, lle, f2, zeta_start):
    """LV3: natural continuation in zeta_0 up to the fold (test body)."""
    ring, _, _ = lle.make_ring(beta2=-3000e-27)
    grid = ring.grid(64)
    step = 0.01
    state = tn.solve_soliton(ring, grid, lle.pump_of(ring, grid, zeta_start, f2))
    last = zeta_start
    for k in range(1, 1500):
        zeta = zeta_start + k * step
        candidate = kx.steady_state(
            state,
            ring,
            grid,
            pump=lle.pump_of(ring, grid, zeta, f2),
            options=tn.OPTIONS,
        )
        if not bool(candidate.success):
            break
        state, last = candidate, zeta
    return last


def lle_mean_power(tn, lle):
    """LV4: the mean power against its large-detuning law (test body)."""
    ring, theta, kappa = lle.make_ring(beta2=-3000e-27)
    grid = ring.grid(256)
    f2, zeta0 = 12.0, 10.0
    state = tn.solve_soliton(ring, grid, lle.pump_of(ring, grid, zeta0, f2))
    d2 = lle.normalised_dispersion(-3000e-27, kappa)
    mean_power = float(state.intracavity_power) * lle.length / theta
    law = f2 / zeta0**2 + 2 / math.pi * math.sqrt(d2 * zeta0)
    return mean_power, law


def lle_raman(tn, lle, zeta_list):
    """LV5: the ratio of the Raman shift to Yi's formula (test body)."""
    raman = kx.DampedOscillator()
    ring, _, kappa = lle.make_ring(beta2=-3000e-27, raman=raman)
    n = 256
    grid = ring.grid(n)
    d2 = lle.normalised_dispersion(-3000e-27, kappa) * kappa
    ratios = []
    for zeta0 in zeta_list:
        state = tn.solve_soliton(ring, grid, lle.pump_of(ring, grid, zeta0, 40.0))
        field = np.asarray(state.field)
        peak = int(np.argmax(np.abs(field)))
        background = field[(peak + n // 2) % n]
        soliton = field - background
        power = np.abs(np.fft.ifft(soliton)) ** 2
        mu = np.asarray(state.mode_index)
        omega = float(np.sum(mu * power) / np.sum(power)) * lle.d1
        shape = np.roll(np.abs(soliton) ** 2, n // 2 - peak)
        half = shape.max() / 2
        above = np.where(shape >= half)[0]
        first, last = above[0], above[-1]
        left = first - 1 + (half - shape[first - 1]) / (shape[first] - shape[first - 1])
        right = last + (shape[last] - half) / (shape[last] - shape[last + 1])
        fwhm = (right - left) * lle.round_trip / n
        tau_s = fwhm / 1.762747174
        yi = -8 * float(raman.raman_time) * d2 / (15 * kappa * lle.d1**2 * tau_s**4)
        if omega >= 0:
            msg = "the soliton shift is not red"
            raise RuntimeError(msg)
        ratios.append(omega / yi)
    return ratios


def lle_dispersive_wave(tn, lle):
    """LV6: peak and phase-matching roots of the dispersive wave (test body)."""
    n = 512
    beta2 = -300e-27
    _, _, kappa = lle.make_ring(beta2=beta2)
    d2_si = lle.normalised_dispersion(beta2, kappa) * kappa
    d3 = -3 * d2_si / 80
    beta3 = -lle.round_trip * d3 / (lle.length * lle.d1**3)
    ring, _, _ = lle.make_ring(beta2=beta2, beta3=beta3)
    grid = ring.grid(n)
    modes = np.linspace(-n / 2, n / 2, 200001)
    d_int = d2_si * modes**2 / 2 + d3 * modes**3 / 6
    side = modes * np.sign(-d3) * np.sign(d2_si) > 5
    out = []
    for zeta0 in (6.0, 10.0):
        state = tn.solve_soliton(ring, grid, lle.pump_of(ring, grid, zeta0, 20.0))
        mu = np.asarray(state.mode_index)
        power = np.asarray(state.mode_power)
        phase = d_int + zeta0 * kappa / 2 + float(state.drift) * lle.d1 * modes
        root = modes[side][np.argmin(np.abs(phase[side]))]
        bare_root = modes[side][np.argmin(np.abs(d_int[side]))]
        wave = (mu * np.sign(root) > 10) & (
            power >= np.maximum(np.roll(power, 1), np.roll(power, -1))
        )
        peak = mu[wave][np.argmax(power[wave])]
        m, p = shift(mu, power)
        out.append(
            {
                "zeta0": zeta0,
                "peak": float(peak),
                "root": float(root),
                "bare_root": float(bare_root),
                "mu": m,
                "line_db": 10 * np.log10(np.maximum(p / p.max(), 1e-300)),
            }
        )
    return out


def lle_scans(ts, lle):
    """LV1 and LV2: scans from vacuum noise against Newton and the existence limit."""
    ring, _, kappa = lle.make_ring(beta2=ts.BETA2)
    grid = ring.grid(ts.N_MODES)
    power = lle.pump_of(ring, grid, 0.0, ts.F2).power
    setup = (ring, grid, power, kappa)

    pump = kx.Pump(power=power, detuning=kappa * 10.0 / 2)
    run_held = jax.jit(lambda key: ts.scan_run(setup, key, 10.0, 20.0, 14))
    held = []
    for key in ts.KEYS:
        result = run_held(key)
        newton = kx.steady_state(
            result.field[-1],
            ring,
            grid,
            pump=pump,
            options=kx.SteadyStateOptions(throw=False),
        )
        entry = {
            "key": key,
            "success": bool(result.success) and bool(newton.success),
            "solitons": ts.count_solitons(result.field[-1]),
        }
        if entry["solitons"] == 1:
            comb = np.asarray(result.comb_power[-1])
            ref = np.asarray(newton.comb_power)
            entry["comb"] = float(np.linalg.norm(comb - ref) / np.linalg.norm(ref))
            entry["transmission"] = abs(
                float(result.transmission[-1]) - float(newton.transmission)
            )
        held.append(entry)

    zeta_end = 18.0
    n_snap = round((zeta_end + 2.0) * ts.PER_UNIT) + 1
    run18 = jax.jit(lambda key: ts.scan_run(setup, key, zeta_end, 0.0, n_snap))
    zeta = np.linspace(-2.0, zeta_end, n_snap)
    limit = math.pi**2 * ts.F2 / 8
    scans = []
    for key in ts.KEYS:
        result = run18(key)
        p = np.abs(np.asarray(result.field)) ** 2
        ratio = p.max(axis=1) / p.mean(axis=1)
        alive = np.where((ratio > 8.0) & (zeta > 5.0))[0]
        entry = {"key": key, "ratio": ratio, "success": bool(result.success)}
        if alive.size:
            last = alive[-1]
            counts = np.array([ts.count_solitons(f) for f in result.field])
            plateau = counts[(zeta >= 8.0) & (np.arange(len(zeta)) <= last)]
            transmission = np.asarray(result.transmission)
            later = min(last + 4, len(transmission) - 1)
            step = float(transmission[later] - transmission[last])
            lag = float(zeta[last] - limit)
            entry |= {
                "lag": lag,
                "step": step,
                "plateau_non_increasing": bool(np.all(np.diff(plateau) <= 0)),
                "good": bool(
                    0.0 <= lag <= 3 * 0.25
                    and np.all(np.diff(plateau) <= 0)
                    and plateau.size > 0
                    and plateau[-1] >= 1
                    and step > 0.18 / 3
                ),
            }
        else:
            entry["good"] = False
        scans.append(entry)
    return held, scans, zeta, limit


def lle_data() -> dict:
    """Every Lugiato-Lefever check of the verification tier."""
    lle = lle_namespace()
    tn, ts, ti = (
        load("test_lle_newton"),
        load("test_lle_scan"),
        load("test_lle_ikeda"),
    )
    rows = []
    timings = {}

    t0 = time.perf_counter()
    scan_held, scans, zeta, limit = lle_scans(ts, lle)
    stage("LV1, LV2: scans from noise", t0)
    timings["scans"] = time.perf_counter() - t0
    one = [h for h in scan_held if h["solitons"] == 1 and h["success"]]
    rows.append(
        check(
            "one-soliton keys of four after a 20-lifetime hold at zeta_0 = 10",
            "a majority of the four keys",
            len(one),
            ts.MAJORITY,
            "test_lv01_scan_from_noise_matches_newton",
            unit="keys",
            at_least=True,
        )
    )
    rtol = ts.RTOL
    rows.append(
        check(
            "comb power of the scanned soliton against Newton, relative L2, worst key",
            "Newton soliton at the final detuning",
            max(h["comb"] for h in one),
            3 * 1.22 * rtol,
            "test_lv01_scan_from_noise_matches_newton",
            unit="",
        )
    )
    rows.append(
        check(
            "transmission of the scanned soliton against Newton, worst key",
            "Newton soliton at the final detuning",
            max(h["transmission"] for h in one),
            3 * 0.44 * rtol,
            "test_lv01_scan_from_noise_matches_newton",
            unit="",
        )
    )
    good = [s for s in scans if s["good"]]
    rows.append(
        check(
            "keys of four whose soliton dies within the lag after pi^2 f^2 / 8",
            "existence limit pi^2 f^2 / 8 = " + f"{limit:.4f}",
            len(good),
            ts.MAJORITY,
            "test_lv02_soliton_dies_at_the_existence_limit",
            unit="keys",
            at_least=True,
        )
    )
    rows.append(
        check(
            "lag of the soliton's end after the limit, worst of the good keys",
            limit,
            max(s["lag"] for s in good) if good else None,
            3 * 0.25,
            "test_lv02_soliton_dies_at_the_existence_limit",
            unit="zeta_0",
        )
    )

    t0 = time.perf_counter()
    for f2, start in ((6.0, 4.0), (12.0, 8.0)):
        last = lle_fold(tn, lle, f2, start)
        law = math.pi**2 * f2 / 8
        rows.append(
            check(
                f"last converged zeta_0 of the continuation at f^2 = {f2:g}",
                law,
                last,
                3 * 0.0044,
                "test_lv03_continuation_fold_at_the_existence_limit",
                unit="zeta_0",
                absolute=True,
            )
        )
    stage("LV3: folds", t0)
    t0 = time.perf_counter()
    mean_power, law = lle_mean_power(tn, lle)
    rows.append(
        check(
            "mean power of the soliton at f^2 = 12, zeta_0 = 10",
            law,
            mean_power,
            3 * 0.0133,
            "test_lv04_mean_power_of_the_soliton",
            unit="",
            relative=mean_power / law - 1,
        )
    )
    stage("LV4: mean power", t0)
    t0 = time.perf_counter()
    zetas = [8.0, 12.0, 16.0, 20.0]
    ratios = lle_raman(tn, lle, zetas)
    for z0, r in zip(zetas, ratios, strict=True):
        tested = z0 >= 16.0
        rows.append(
            check(
                f"Raman shift over Yi's formula at zeta_0 = {z0:g}",
                1.0,
                r,
                3 * 0.019 if tested else None,
                "test_lv05_raman_self_frequency_shift",
                unit="",
                relative=r - 1,
                tested=tested,
            )
        )
    stage("LV5: Raman shift", t0)
    t0 = time.perf_counter()
    waves = lle_dispersive_wave(tn, lle)
    rows.extend(
        check(
            f"dispersive wave peak at zeta_0 = {w['zeta0']:g}, phase-matching root",
            w["root"],
            w["peak"],
            3 * 0.37,
            "test_lv06_dispersive_wave_phase_matching",
            unit="modes",
            absolute=True,
            bare_distance=abs(w["peak"] - w["bare_root"]),
        )
        for w in waves
    )
    stage("LV6: dispersive wave", t0)
    t0 = time.perf_counter()
    ikeda = [ti.ikeda_comb_power(lle, q) for q in ti.QUALITY_FACTORS]
    alphas = np.array([a for a, _ in ikeda])
    differences = np.array([d for _, d in ikeda])
    slope = float(np.polyfit(np.log(alphas), np.log(np.abs(differences)), 1)[0])
    rows.append(
        check(
            "Ikeda minus mean-field comb power over alpha_tot, worst of three",
            "mean-field Newton soliton",
            float(np.max(np.abs(differences) / alphas)),
            3 * 0.506,
            "test_lv07_ikeda_map_converges_to_the_mean_field",
            unit="",
        )
    )
    rows.append(
        check(
            "log-log slope of the Ikeda difference against alpha_tot",
            1.0,
            slope,
            None,
            "test_lv07_ikeda_map_converges_to_the_mean_field",
            unit="",
            band=[1 - 3 * 0.06, 1 + 3 * 0.06],
        )
    )
    stage("LV7: Ikeda", t0)
    return {
        "rows": rows,
        "ikeda_alpha": alphas,
        "ikeda_difference": differences,
        "raman_zeta": zetas,
        "raman_ratio": ratios,
        "scan_zeta": zeta,
        "scans": scans,
        "limit": limit,
        "waves": waves,
    }


def draw_lle_ikeda(fig, t, d) -> None:
    """Mean-field error of the Ikeda map against the round-trip loss."""
    ax = fig.subplots()
    a, e = d["ikeda_alpha"], np.abs(d["ikeda_difference"])
    ax.loglog(a, e, "o-", color=t["trace"], ms=3)
    ax.loglog(a, 3 * 0.506 * a, color=t["muted"], lw=0.7, ls=DASH)
    ax.text(
        a[-1],
        3 * 0.506 * a[-1] * 1.25,
        "tolerance",
        color=t["muted"],
        fontsize=6,
        ha="right",
    )
    ax.set_xlabel(r"round-trip loss $\alpha_\mathrm{tot}$")
    ax.set_ylabel("relative difference of comb power")


def draw_lle_raman(fig, t, d) -> None:
    """Ratio of the measured Raman shift to Yi's formula, against detuning."""
    ax = fig.subplots()
    z, r = np.array(d["raman_zeta"]), np.array(d["raman_ratio"])
    ax.axhspan(1 - 3 * 0.019, 1 + 3 * 0.019, xmin=0.55, color=t["hair"], lw=0)
    ax.plot(z, r, "o-", color=t["trace"], ms=3)
    ax.axhline(1.0, color=t["muted"], lw=0.7, ls=DASH)
    ax.text(8.2, 1.025, "tested from 16", color=t["muted"], fontsize=6)
    ax.set_xlabel(r"detuning $\zeta_0$")
    ax.set_ylabel("shift over Yi's formula")


def draw_lle_scan(fig, t, d) -> None:
    """Peak over mean power along four scans from noise, and the existence limit."""
    ax = fig.subplots()
    zeta = d["scan_zeta"]
    for entry in d["scans"][1:]:
        ax.plot(zeta, entry["ratio"], color=t["muted"], lw=0.6)
    ax.plot(zeta, d["scans"][0]["ratio"], color=t["trace"], lw=0.9)
    ax.axvline(d["limit"], color=t["ink"], lw=0.7, ls=DASH)
    ax.text(
        d["limit"] - 0.15,
        ax.get_ylim()[1] * 0.9,
        r"$\pi^2f^2/8$",
        color=t["ink"],
        fontsize=6,
        ha="right",
    )
    ax.set_xlabel(r"detuning $\zeta_0$")
    ax.set_ylabel("peak power over mean power")


def draw_lle_wave(fig, t, d) -> None:
    """Comb lines with a dispersive wave, and the phase-matching roots."""
    ax = fig.subplots()
    w = d["waves"][1]
    ax.vlines(w["mu"], -120, w["line_db"], color=t["trace"], lw=0.5)
    ax.axvline(w["root"], color=t["ink"], lw=0.7, ls=DASH)
    ax.axvline(w["bare_root"], color=t["muted"], lw=0.7, ls=DASH)
    ax.set_ylim(-120, 3)
    ax.set_xlabel(r"mode number $\mu$")
    ax.set_ylabel("line power (dB)")


# --- main ---------------------------------------------------------------------


def jsonable(value):
    """Convert arrays and numpy scalars of a result tree into JSON types."""
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> None:
    """Compute the data, write the figures and ``validation.json``."""
    start = time.perf_counter()
    from kerrax_figures import register_fonts

    register_fonts()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}

    t0 = time.perf_counter()
    d = dudley_data()
    render("dudley-spectrum", draw_dudley_spectrum, d)
    render("dudley-convergence", draw_dudley_convergence, d)
    summary["dudley"] = {
        "rows": d["rows"],
        "steps": d["steps"],
        "rtols": d["rtols"],
        "rel2": d["rel2"],
    }
    stage("supercontinuum benchmark", t0)

    t0 = time.perf_counter()
    d = raman_data()
    render("raman-centroid", draw_raman_centroid, d)
    render("raman-error", draw_raman_error, d)
    summary["raman_shift"] = {
        "rows": d["rows"],
        "t0_fs": d["t0_fs"],
        "error": d["error"],
        "fit_slope": d["fit_slope"],
        "gordon_slope": d["gordon_slope"],
    }
    stage("Raman self-frequency shift", t0)

    t0 = time.perf_counter()
    d = laws_data()
    render("laws-error", draw_laws_error, d)
    render("laws-ladder", draw_laws_ladder, d)
    summary["solver_laws"] = {"rows": d["rows"]}
    stage("solver laws", t0)

    t0 = time.perf_counter()
    d = lle_data()
    render("lle-ikeda", draw_lle_ikeda, d)
    render("lle-raman", draw_lle_raman, d)
    render("lle-scan", draw_lle_scan, d)
    render("lle-wave", draw_lle_wave, d)
    summary["lle"] = {
        "rows": d["rows"],
        "ikeda_alpha": d["ikeda_alpha"],
        "ikeda_difference": d["ikeda_difference"],
        "limit": d["limit"],
        "waves": [
            {k: v for k, v in w.items() if k not in ("mu", "line_db")}
            for w in d["waves"]
        ],
    }
    stage("Lugiato-Lefever checks", t0)

    (OUT / "validation.json").write_text(
        json.dumps(jsonable(summary), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    stage("total", start)


if __name__ == "__main__":
    main()
