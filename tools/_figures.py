"""Helpers shared by the scripts that draw the documentation figures.

Both scripts run as ``python tools/<script>.py``, so this module is found next
to them on ``sys.path[0]`` and needs no package.
"""

import time

import numpy as np

# Colours of the two site themes and the matplotlib style file of each
# (``docs/_mpl``); the front-page script adds the ground colour of its cells.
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
DASH = (0, (4, 3))


def stage(name: str, start: float) -> None:
    """Print the wall time of one stage."""
    print(f"[{time.perf_counter() - start:7.1f} s] {name}", flush=True)


def shift(mu: np.ndarray, *arrays: np.ndarray):
    """Sort the spectrum arrays from FFT order to increasing mode number."""
    order = np.argsort(mu)
    return (mu[order], *(a[order] for a in arrays))
