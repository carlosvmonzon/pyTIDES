"""
tests/helpers/precision.py

Standard/multiple-precision helpers shared across the std/mpfr parametrized
tests (test_kepler.py, test_lorenz.py).

``exotides`` (src/exotides/) is importable because the package is installed
in editable mode (``pip install -e .`` from the repository root, see
README.md) -- no ``sys.path`` manipulation needed for it. This package
(tests/helpers/) is test-only support code, never imported by ``exotides``
itself, so it isn't installed. The test files live in subject subfolders
(tests/core/, tests/physics/, ...): pytest puts tests/ on ``sys.path``
(``pythonpath`` in pyproject.toml), and each test file that uses this
package also inserts tests/ itself, so that ``from helpers import ...``
resolves when the file is run directly as a script (``python
tests/core/test_kepler.py``, from any directory).

``PYTHON_DIR`` is the repository root (the name dates from an older layout
in which the package lived in a ``Python/`` subfolder); figures are saved
under it.
"""

from pathlib import Path

import numpy as np

from exotides.core import HAS_GMPY2, gmpy2


PYTHON_DIR = Path(__file__).resolve().parents[2]


def assert_close(actual, expected, tol, label):
    # Common check: the maximum absolute error, as computed by the C drivers
    # when they compare the final state with a reference.
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    error = float(np.max(np.abs(actual - expected)))
    assert error < tol, f"{label}: error={error:.17e}, tol={tol:.17e}"
    return error


def parse_precision_mode(argv, script_name):
    args = list(argv)[1:]
    if len(args) == 0:
        return "std"
    mode = args[0].lower()
    if mode not in {"std", "mpfr"}:
        raise SystemExit(f"usage: python {script_name} [std|mpfr]")
    return mode


def mpfr_available_or_skip(label):
    if HAS_GMPY2:
        return True
    print(f"{label} mpfr: SKIP (gmpy2 is not installed)")
    return False


def configure_precision(mode, precision=128):
    if mode == "mpfr":
        if not mpfr_available_or_skip("precision mode"):
            return False
        gmpy2.get_context().precision = precision
    return True


def to_precision(value, mode="std"):
    if mode == "mpfr":
        return gmpy2.mpfr(str(value))
    return float(value)


def vector_to_precision(values, mode):
    return [to_precision(value, mode) for value in values]


def solver_settings(mode, std_tol=1e-15, mpfr_tol="1e-30", std_maxord=26, mpfr_maxord=40):
    if mode == "mpfr":
        return {
            "tolrel": gmpy2.mpfr(mpfr_tol),
            "tolabs": gmpy2.mpfr(mpfr_tol),
            "maxord": mpfr_maxord,
            "minord": 8,
        }
    return {
        "tolrel": std_tol,
        "tolabs": std_tol,
        "maxord": std_maxord,
        "minord": 6,
    }
