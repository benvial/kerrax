"""Every script in ``examples/`` runs to completion.

An exit code of zero catches API drift and solver failures (the examples keep
the default ``throw=True`` wherever a failure would be a bug); the numbers they
print are not parsed, so their wording stays free.
"""

import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
# The runtime budget of an example is one minute on an 8-core CPU; ten times
# that absorbs a loaded CI worker and the first-call compilation.
TIMEOUT = 600.0


def test_examples_exist():
    assert {p.name for p in EXAMPLES} >= {
        "comb_gradient.py",
        "gradient.py",
        "soliton_comb.py",
        "soliton_steps.py",
        "supercontinuum.py",
    }


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_example_runs(path):
    start = time.perf_counter()
    done = subprocess.run(
        [sys.executable, str(path)],
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )
    wall = time.perf_counter() - start
    assert done.returncode == 0, (
        f"{path.name} failed after {wall:.0f} s:\n{done.stderr}"
    )
