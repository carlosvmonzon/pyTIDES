"""
tests/core/test_generic.py

Verification of the generic Taylor-series generator (exotides/generic/mincseries.py,
exotides/generic/tracing.py): right-hand sides written as ordinary Python functions,
traced once and integrated by TidesSolver.

Checks:
1. Every elementary operation (+, -, *, /, powers, exp, log, sin, cos, tan,
   sqrt), through quadratures whose solutions are known in closed form.
2. Nonlinear and non-autonomous ODEs with closed-form solutions: a forced
   harmonic oscillator, the logistic equation, and the Riccati equation
   y' = 1 + y^2 (y = tan t) close to its pole.
3. Conserved quantities over many periods: the pendulum (energy), the
   Lotka-Volterra predator-prey system (its first integral), the free rigid
   body tumbling near its unstable axis (energy and |L|^2), and the circular
   restricted three-body problem (Jacobi constant). Equilibria, where every
   Taylor coefficient of order >= 1 is zero, are kept exactly (with one
   warning), and coefficients that vanish only at the initial time
   (y' = t^30 from t = 0) do not stop the solution from moving.
4. The Lorenz and Kepler systems give the same Taylor coefficients as the
   hand-written generators of the C TIDES examples (tests/helpers/
   reference_problems.py), and the Newtonian N-body equations written as a
   Python function those of ``nbody_mincseries`` for N = 2, 3 and 5.
5. Arbitrary precision (gmpy2.mpfr), if gmpy2 is installed.
6. A right-hand side that needs the value of a traced quantity is rejected.
7. The two Numba cores (one operation after another, or in groups) give the same
   coefficients bit by bit and fail alike, and the right one is chosen.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from exotides.core import HAS_GMPY2, TidesSolver, gmpy2
from exotides.forces import make_nbody_mincseries
from exotides.generic import _fast_tape, make_mincseries
from exotides.generic.mincseries import mincseries_from_tape, trace
from exotides.nbody import nbody_mincseries
from exotides.generic.tracing import cos, exp, log, sin, sqrt, tan

# tests/ on sys.path for the shared helpers package, also when this file runs as a script.
_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from helpers import kepler_mincseries, lorenz_mincseries  # noqa: E402

TOL = dict(tolrel=1e-15, tolabs=1e-15)


def integrate(rhs, y0, p, tend, dt, **settings):
    """Trace ``rhs`` and integrate it from t = 0; returns (t_hist, states)."""
    f = make_mincseries(rhs, nvar=len(y0), npar=len(p))
    solver = TidesSolver(mincseries_func=f, nvar=len(y0), npar=len(p), **(settings or TOL))
    return solver.solve(list(y0), list(p), tini=0.0, tend=tend, dt=dt)


def taylor_coefficients(mincseries, v, p, order):
    xvar = np.zeros((order + 1, len(v) + 1))
    mincseries(0.25, np.asarray(v, dtype=float), np.asarray(p, dtype=float), xvar, order, order)
    return xvar


# ---------------------------------------------------------------------------
# 1-2. Closed-form solutions
# ---------------------------------------------------------------------------

def test_elementary_operations():
    """Quadratures and a linear ODE with closed-form solutions on [0, 1]."""

    def rhs(t, y, p):
        return [
            y[0],                      # exp(t)
            1.0 / (1.0 + t * t),       # atan(t)
            sqrt(1.0 + t),             # (2/3)((1+t)^1.5 - 1)
            log(1.0 + t),              # (1+t)log(1+t) - t
            cos(t) - 2.0 * sin(t),     # sin(t) + 2cos(t) - 2
            tan(t) + exp(-t),          # -log(cos t) + 1 - exp(-t)
        ]

    _, states = integrate(rhs, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [], tend=1.0, dt=1.0)
    expected = [
        math.e,
        math.atan(1.0),
        2.0 / 3.0 * (2.0 ** 1.5 - 1.0),
        2.0 * math.log(2.0) - 1.0,
        math.sin(1.0) + 2.0 * math.cos(1.0) - 2.0,
        -math.log(math.cos(1.0)) + 1.0 - math.exp(-1.0),
    ]
    error = np.max(np.abs(states[-1] - expected))
    assert error < 1e-13, f"elementary operations: max error {error:.3e}"
    return error


def forced_oscillator(t, y, p):
    """x'' + x = cos(2t): the time appears explicitly in the right-hand side."""
    x, v = y
    return [v, -x + cos(2.0 * t)]


def logistic(t, y, p):
    r, K = p
    return [r * y[0] * (1.0 - y[0] / K)]


def riccati(t, y, p):
    return [1.0 + y[0] * y[0]]


CLOSED_FORM = {
    # name: (rhs, y0, p, tend, exact solution at tend)
    "forced oscillator": (
        forced_oscillator, [0.0, 0.0], [], 10.0,
        lambda t: [(math.cos(t) - math.cos(2 * t)) / 3.0, (-math.sin(t) + 2 * math.sin(2 * t)) / 3.0],
    ),
    "logistic": (
        logistic, [0.1], [1.5, 2.0], 8.0,
        lambda t: [2.0 / (1.0 + (2.0 / 0.1 - 1.0) * math.exp(-1.5 * t))],
    ),
    "Riccati (tan t near its pole)": (riccati, [0.0], [], 1.5, lambda t: [math.tan(t)]),
}


@pytest.mark.parametrize("name", list(CLOSED_FORM))
def test_closed_form_solutions(name):
    rhs, y0, p, tend, exact = CLOSED_FORM[name]
    _, states = integrate(rhs, y0, p, tend=tend, dt=tend / 4)
    expected = np.array(exact(tend))
    error = float(np.max(np.abs(states[-1] - expected) / np.maximum(1.0, np.abs(expected))))
    assert error < 1e-12, f"{name}: relative error {error:.3e}"
    return error


# ---------------------------------------------------------------------------
# 3. Conserved quantities
# ---------------------------------------------------------------------------

def pendulum(t, y, p):
    theta, omega = y
    return [omega, -p[0] * sin(theta)]


def lotka_volterra(t, y, p):
    x, yy = y
    alpha, beta, delta, gamma = p
    return [alpha * x - beta * x * yy, delta * x * yy - gamma * yy]


def rigid_body(t, y, p):
    """Euler's equations for the angular momentum L of a free rigid body (body frame)."""
    L1, L2, L3 = y
    I1, I2, I3 = p
    return [(1.0 / I3 - 1.0 / I2) * L2 * L3,
            (1.0 / I1 - 1.0 / I3) * L3 * L1,
            (1.0 / I2 - 1.0 / I1) * L1 * L2]


MU_EARTH_MOON = 0.01215


def cr3bp(t, y, p):
    """Circular restricted three-body problem in the rotating frame (unit distance and mean motion)."""
    x, yy, z, vx, vy, vz = y
    mu = p[0]
    r1_3 = ((x + mu) ** 2 + yy * yy + z * z) ** -1.5
    r2_3 = ((x - 1.0 + mu) ** 2 + yy * yy + z * z) ** -1.5
    return [vx, vy, vz,
            2.0 * vy + x - (1.0 - mu) * (x + mu) * r1_3 - mu * (x - 1.0 + mu) * r2_3,
            -2.0 * vx + yy - (1.0 - mu) * yy * r1_3 - mu * yy * r2_3,
            -(1.0 - mu) * z * r1_3 - mu * z * r2_3]


def jacobi_constant(s, mu):
    x, yy, z, vx, vy, vz = s.T
    r1 = np.sqrt((x + mu) ** 2 + yy ** 2 + z ** 2)
    r2 = np.sqrt((x - 1.0 + mu) ** 2 + yy ** 2 + z ** 2)
    return x ** 2 + yy ** 2 + 2.0 * (1.0 - mu) / r1 + 2.0 * mu / r2 - (vx ** 2 + vy ** 2 + vz ** 2)


INVARIANTS = {
    # name: (rhs, y0, p, tend, dt, invariants(states, p) -> one column per quantity)
    "pendulum (energy)": (
        pendulum, [2.5, 0.0], [1.0], 20.0, 0.5,
        lambda s, p: 0.5 * s[:, 1:2] ** 2 - p[0] * np.cos(s[:, 0:1]),
    ),
    "Lotka-Volterra (first integral)": (
        lotka_volterra, [6.0, 1.0], [1.0, 0.5, 0.2, 0.8], 60.0, 1.0,  # equilibrium at (4, 2)
        lambda s, p: (p[2] * s[:, 0] - p[3] * np.log(s[:, 0]) + p[1] * s[:, 1] - p[0] * np.log(s[:, 1]))[:, None],
    ),
    "rigid body near its unstable axis (energy, |L|^2)": (
        rigid_body, [0.01, 1.0, 0.01], [1.0, 2.0, 3.0], 60.0, 1.0,
        lambda s, p: np.column_stack([np.sum(s ** 2 / (2.0 * np.asarray(p)), axis=1), np.sum(s ** 2, axis=1)]),
    ),
    "restricted three-body problem (Jacobi constant)": (
        cr3bp, [-MU_EARTH_MOON + 0.3, 0.0, 0.02, 0.0, 1.5, 0.0], [MU_EARTH_MOON], 20.0, 0.5,
        lambda s, p: jacobi_constant(s, p[0])[:, None],
    ),
}


@pytest.mark.parametrize("name", list(INVARIANTS))
def test_conserved_quantities(name):
    rhs, y0, p, tend, dt, invariants = INVARIANTS[name]
    _, states = integrate(rhs, y0, p, tend=tend, dt=dt)
    values = invariants(np.asarray(states, dtype=float), p)
    drift = float(np.max(np.abs(values - values[0]) / np.abs(values[0])))
    assert drift < 1e-12, f"{name}: relative drift {drift:.3e}"
    if rhs is rigid_body:       # not trivially conserved: the body flips
        assert np.min(states[:, 1]) < -0.9 and np.max(states[:, 1]) > 0.9
    return drift


def test_equilibrium_is_kept_exactly():
    """
    Lotka-Volterra started at its equilibrium (4, 2): every Taylor
    coefficient of order >= 1 is zero. The solver keeps the state constant
    on the whole output grid, forward and backward in time, and warns once.
    """
    for tend in (10.0, -10.0):
        with pytest.warns(RuntimeWarning, match="equilibrium") as record:
            t_hist, states = integrate(lotka_volterra, [4.0, 2.0], [1.0, 0.5, 0.2, 0.8], tend=tend, dt=1.0)
        assert sum("equilibrium" in str(w.message) for w in record) == 1, "warned more than once"
        assert len(t_hist) == 11 and float(t_hist[-1]) == tend
        assert np.all(np.asarray(states) == [4.0, 2.0])


def test_momentarily_zero_coefficients():
    """
    y' = t^30 from t = 0: every coefficient the solver computes vanishes at
    t = 0, yet the solution y = t^31/31 moves afterwards. The solver steps
    only to the next output point before re-evaluating, so it still
    integrates it correctly.
    """
    with pytest.warns(RuntimeWarning, match="equilibrium"):
        _, states = integrate(lambda t, y, p: [t ** 30], [0.0], [], tend=1.2, dt=0.3)
    exact = 1.2 ** 31 / 31.0
    error = abs(float(states[-1][0]) - exact) / exact
    assert error < 1e-12, f"y' = t^30: relative error {error:.3e}"
    return error


# ---------------------------------------------------------------------------
# 4. Same coefficients as the hand-written generators
# ---------------------------------------------------------------------------

def lorenz(t, y, p):
    x, yy, z = y
    sigma, rho, beta = p
    return [sigma * (yy - x), x * (rho - z) - yy, x * yy - beta * z]


def kepler(t, y, p):
    x, yy, vx, vy = y
    r3inv = (x * x + yy * yy) ** -1.5
    return [vx, vy, -p[0] * x * r3inv, -p[0] * yy * r3inv]


def nbody_rhs(t, y, p):
    """Newtonian N-body equations; y = [x, y, z, vx, vy, vz] per body, p = [G, m_0, ...]."""
    G = p[0]
    n = len(y) // 6
    acc = [[0.0, 0.0, 0.0] for _ in range(n)]
    for j in range(n):
        for k in range(j + 1, n):
            d = [y[6 * k + c] - y[6 * j + c] for c in range(3)]
            r3inv = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) ** -1.5
            for c in range(3):
                acc[j][c] = acc[j][c] + G * p[1 + k] * d[c] * r3inv
                acc[k][c] = acc[k][c] - G * p[1 + j] * d[c] * r3inv
    derivatives = []
    for j in range(n):
        derivatives += [y[6 * j + 3], y[6 * j + 4], y[6 * j + 5]] + acc[j]
    return derivatives


def handwritten_nbody(t, v, p, XVAR, ORDER, MO):
    return nbody_mincseries(t, v, p, XVAR, ORDER, MO, use_numba=False)


def test_coefficients_match_handwritten_generators():
    order = 24
    cases = [
        (lorenz, lorenz_mincseries, [-13.7636106821342, -19.5787519424518, 27.0], [10.0, 28.0, 8.0 / 3.0]),
        (kepler, kepler_mincseries, [1.0, 0.1, -0.2, 1.1], [1.0]),
    ]
    rng = np.random.default_rng(2026)
    for n in (2, 3, 5):
        cases.append((nbody_rhs, handwritten_nbody, rng.normal(size=6 * n), [1.0, *rng.uniform(0.2, 2.0, n)]))
    worst = 0.0
    for rhs, reference, v, p in cases:
        generic = taylor_coefficients(make_mincseries(rhs, nvar=len(v), npar=len(p)), v, p, order)
        handwritten = taylor_coefficients(reference, v, p, order)
        scale = np.max(np.abs(handwritten), axis=1, keepdims=True)
        diff = float(np.max(np.abs(generic - handwritten) / scale))
        assert diff < 1e-13, f"{rhs.__name__}, {len(v)} variables: coefficients differ by {diff:.3e}"
        worst = max(worst, diff)
    return worst


# ---------------------------------------------------------------------------
# 5-7. Arbitrary precision; what cannot be traced
# ---------------------------------------------------------------------------

def test_arbitrary_precision():
    if not HAS_GMPY2:
        pytest.skip("gmpy2 is not installed")
    context = gmpy2.get_context()
    saved = context.precision
    context.precision = 200
    try:
        f = make_mincseries(lambda t, y, p: [y[0]], nvar=1)
        tol = gmpy2.mpfr("1e-45")
        solver = TidesSolver(mincseries_func=f, nvar=1, npar=0, tolrel=tol, tolabs=tol,
                             maxord=60, minord=10, is_mpfr=True)
        _, states = solver.solve([gmpy2.mpfr(1)], [], tini=0.0, tend=1.0, dt=1.0)
        error = abs(states[-1][0] - gmpy2.exp(gmpy2.mpfr(1)))
        assert error < gmpy2.mpfr("1e-40"), f"exp(1) at 200 bits: error {float(error):.3e}"
        return float(error)
    finally:
        context.precision = saved


def every_operation(t, y, p):
    """Four similar chains with every operation, and nodes that depend on constants, time and parameters only."""
    out = []
    for j in range(4):
        a, b = y[2 * j], y[2 * j + 1]
        c = p[0] * p[1] + j
        out.append(sin(a) * cos(b) - tan(0.3 * a) / (2.0 + b * b) + c * t - (-a) / p[1])
        out.append(exp(-a * a) + log(3.0 + b * a) * sqrt(1.0 + b ** 2) + (c - a) ** 3 / c + sin(t) - 1.0 / (2.0 + a))
    return out


def n_body_with(relativity=None, oblate=(), orbits=None):
    f = make_nbody_mincseries(3, relativity=relativity, oblate=oblate, orbits=orbits)
    return f.tape, f.outputs, f.nvar, f.npar


CORE_CASES = {
    "every operation": lambda: (*trace(every_operation, 8, 2), 8, 2),
    "one convolution": lambda: (*trace(lambda t, y, p: [y[1], -sin(y[0])], 2, 0), 2, 0),
    "no operations": lambda: (*trace(lambda t, y, p: [y[1], p[0]], 2, 1), 2, 1),
    "eih": lambda: n_body_with("eih"),
    "eih and zonal, Jacobi": lambda: n_body_with("eih", ((0, (2, 3, 4)),), (((0,), (1,)), ((0, 1), (2,)))),
}


@pytest.mark.skipif(not _fast_tape.HAS_NUMBA, reason="numba is not installed")
@pytest.mark.parametrize("name", CORE_CASES)
def test_numba_cores_are_bit_identical(name):
    tape, outputs, nvar, npar = CORE_CASES[name]()
    rng = np.random.default_rng(5)
    v, p = rng.normal(size=nvar), rng.uniform(0.5, 1.5, npar)
    if name.startswith("eih"):
        p[4] = 50.0  # speed of light
    scalar, vectorized, automatic = (mincseries_from_tape(tape, outputs, nvar, npar, use_numba=core)
                                     for core in ("scalar", "vectorized", None))
    max_order = 24
    a, b, c = np.zeros((3, max_order + 1, nvar + 1))
    # Later calls find the work arrays used, with other orders and values.
    for order, t in ((20, 0.3), (9, 0.3), (24, -1.7), (1, 0.0)):
        for f, x in ((scalar, a), (vectorized, b), (automatic, c)):
            f(t, v, p, x, order, max_order)
        assert np.isfinite(a).all() and np.any(a[1, 1:])
        assert np.array_equal(a, b) and np.array_equal(a, c)
        v = 0.9 * v


@pytest.mark.skipif(not _fast_tape.HAS_NUMBA, reason="numba is not installed")
def test_numba_cores_fail_alike():
    for rhs in (lambda t, y, p: [1.0 / y[0], y[1]], lambda t, y, p: [y[0] / p[0], y[1]], lambda t, y, p: [log(y[0]), y[1]]):
        for core in ("scalar", "vectorized"):
            with pytest.raises(ZeroDivisionError):
                taylor_coefficients(make_mincseries(rhs, nvar=2, npar=1, use_numba=core), [0.0, 1.0], [0.0], 6)


@pytest.mark.skipif(not _fast_tape.HAS_NUMBA, reason="numba is not installed")
def test_choice_of_numba_core():
    few = trace(lambda t, y, p: [y[1], -sin(y[0])], 2, 0)
    many = make_nbody_mincseries(5, relativity="eih")
    assert isinstance(_fast_tape.encode(*few, 2), _fast_tape.EncodedTape)
    assert isinstance(_fast_tape.encode(*few, 2, "vectorized"), _fast_tape.GroupedTape)
    assert isinstance(_fast_tape.encode(many.tape, many.outputs, 30), _fast_tape.GroupedTape)
    assert isinstance(_fast_tape.encode(many.tape, many.outputs, 30, "scalar"), _fast_tape.EncodedTape)
    with pytest.raises(ValueError, match="use_numba"):
        make_mincseries(lambda t, y, p: [y[1], -y[0]], nvar=2, use_numba="vectorised")
    with pytest.raises(ValueError, match="use_numba"):
        make_nbody_mincseries(3, relativity="pn", use_numba="vectorised")


def test_value_dependent_rhs_is_rejected():
    def branching(t, y, p):
        return [y[0] if y[0] > 0 else -y[0]]

    with pytest.raises(TypeError):
        make_mincseries(branching, nvar=1)


def main():
    print(f"elementary operations: max error {test_elementary_operations():.3e}")
    for name in CLOSED_FORM:
        print(f"{name}: relative error {test_closed_form_solutions(name):.3e}")
    for name in INVARIANTS:
        print(f"{name}: relative drift {test_conserved_quantities(name):.3e}")
    test_equilibrium_is_kept_exactly()
    print("Lotka-Volterra equilibrium kept exactly, forward and backward, one warning: OK")
    print(f"y' = t^30 from t = 0 (coefficients vanish only there): relative error {test_momentarily_zero_coefficients():.3e}")
    print("Lorenz, Kepler and N-body coefficients vs hand-written: max relative difference "
          f"{test_coefficients_match_handwritten_generators():.3e}")
    if HAS_GMPY2:
        print(f"exp(1) at 200 bits: error {test_arbitrary_precision():.3e}")
    test_value_dependent_rhs_is_rejected()
    print("value-dependent right-hand side rejected: OK")


if __name__ == "__main__":
    main()
