"""
tests/integrators/close_approach/test_sundman.py

Sundman time transformations (exotides/integrators/close_approach/sundman.py):

1. A two-body orbit with e = 0.99 integrated in the fictitious time with
   g = r**alpha of the pair and with g = 1/U: outputs exactly at the
   requested physical times, back to the initial state after whole periods
   (to ~1e-9 over 20 periods) and with fewer than half the steps of the
   integration in physical time.
2. A non-autonomous equation, dy/dt = cos(t) y with y = exp(sin t): the
   physical time reaches the right-hand side correctly.
3. Backward integration returns to the initial state.
4. Invalid input raises.
"""

import math

import numpy as np
import pytest

from exotides.core import TidesSolver
from exotides.forces import make_nbody_mincseries
from exotides.integrators.close_approach.sundman import TimeTransformedSystem
from exotides.generic.tracing import cos

TOL = dict(tolrel=1e-14, tolabs=1e-14)


def two_body(e, m0=1.0, m1=0.5, a=1.0):
    """Barycentric state starting at apocentre, parameters and period."""
    M = m0 + m1
    r = a * (1.0 + e)
    v = math.sqrt(M * (1.0 - e) / (a * (1.0 + e)))
    rel = np.array([r, 0.0, 0.0, 0.0, v, 0.0])
    y = np.concatenate([-m1 / M * rel, m0 / M * rel])
    return y, np.array([1.0, m0, m1]), 2.0 * math.pi * math.sqrt(a ** 3 / M)


@pytest.mark.parametrize("kwargs", [dict(pair=(0, 1)), dict(pair=(1, 0), alpha=1.0), dict()])
def test_eccentric_orbit_closes(kwargs):
    y0, p, P = two_body(0.99)
    n_orbits = 20
    plain = TidesSolver(make_nbody_mincseries(2), 12, 3, **TOL)
    plain.solve(y0, p, 0.0, n_orbits * P, P)

    system = TimeTransformedSystem.nbody(2, **kwargs)
    t, states = system.integrate(y0, p, 0.0, n_orbits * P, P, **TOL)
    assert np.array_equal(t, np.array([k * P for k in range(n_orbits + 1)]))
    errors = np.max(np.abs(states - y0), axis=1)
    ratio = system.last_run_stats["accepted_steps"] / plain.last_run_stats["accepted_steps"]
    print(f"{kwargs}: max error after whole periods {errors.max():.2e}, steps ratio {ratio:.2f}")
    assert errors.max() < 1e-9
    assert ratio < 0.5


def test_non_autonomous_equation():
    def rhs(t, y, p):
        return [cos(t) * y[0]]

    def g(y, p):
        return 1.0 / (1.0 + y[0] * y[0])

    system = TimeTransformedSystem(rhs, 1, 0, g)
    t, states = system.integrate([1.0], [], 0.0, 20.0, 0.5, **TOL)
    assert np.max(np.abs(states[:, 0] - np.exp(np.sin(t)))) < 1e-12


def test_backward_integration():
    y0, p, P = two_body(0.9)
    system = TimeTransformedSystem.nbody(2)
    _, forward = system.integrate(y0, p, 0.0, 3.3 * P, 1.1 * P, **TOL)
    t, back = system.integrate(forward[-1], p, 3.3 * P, 0.0, -1.1 * P, **TOL)
    assert t[-1] == 0.0
    assert np.max(np.abs(back[-1] - y0)) < 1e-10


def test_invalid_input_raises():
    with pytest.raises(ValueError, match="out of range"):
        TimeTransformedSystem.nbody(2, pair=(0, 2))
    with pytest.raises(ValueError, match="two different"):
        TimeTransformedSystem.nbody(2, pair=(1, 1))
    system = TimeTransformedSystem(lambda t, y, p: [y[0]], 1, 0, lambda y, p: y[0])
    with pytest.raises(ValueError, match="positive"):
        system.integrate([-1.0], [], 0.0, 1.0, 0.5)
    with pytest.raises(ValueError, match="whole"):
        system.integrate([1.0], [], 0.0, 1.0, 0.3)
