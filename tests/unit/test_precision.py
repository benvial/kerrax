import os
import subprocess
import sys

# Run in a fresh interpreter, with the environment override removed: the point
# is what `import kerrax` itself does to a default JAX.
_ENV = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}


def _run(code: str) -> str:
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_ENV,
        check=True,
        timeout=120,
    )
    return out.stdout.strip()


def test_import_enables_x64_and_pulses_are_complex128():
    code = (
        "import jax\n"
        "print(jax.config.jax_enable_x64)\n"
        "import kerrax as kx\n"
        "print(jax.config.jax_enable_x64)\n"
        "g = kx.Grid(64, 1e-12, 1550e-9)\n"
        "print(kx.sech_pulse(g, peak_power=1.0, t0=1e-13).dtype)\n"
        "print(kx.gaussian_pulse(g, peak_power=1.0, t0=1e-13).dtype)\n"
    )
    # Exact: a flag and dtype names. The first line shows JAX's default is off.
    assert _run(code).split() == ["False", "True", "complex128", "complex128"]


def test_x64_guard_names_the_remedy_when_switched_off():
    code = (
        "import jax, kerrax\n"
        "from kerrax._precision import _check_x64\n"
        "_check_x64()\n"
        "jax.config.update('jax_enable_x64', False)\n"
        "try:\n"
        "    _check_x64()\n"
        "except RuntimeError as e:\n"
        "    print('jax_enable_x64' in str(e))\n"
    )
    assert _run(code) == "True"
