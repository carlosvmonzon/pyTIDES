"""
tests/integrators/close_approach/test_ks.py

Kustaanheimo-Stiefel regularisation of one pair (exotides/integrators/close_approach/ks.py):

1. KS <-> Cartesian round trip, with the bilinear relation satisfied.
2. A head-on collision orbit (two bodies released at rest): the regularised
   integration passes through the collision and returns to the initial
   state after whole periods.
3. A Kepler orbit with e = 0.9999 closes after 20 periods to ~1e-14 with
   20 times fewer steps than the integration in physical time.
4. A triple (both pair orderings) agrees with the plain N-body integration;
   energy and the bilinear relation are conserved.
5. Invalid input raises.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from exotides.core import TidesSolver
from exotides.forces import make_nbody_mincseries
from exotides.integrators.close_approach.ks import KSRegularizedSystem, cartesian_from_ks, ks_from_cartesian
from exotides.nbody import compute_energy

# tests/ on sys.path for the shared helpers package, also when this file runs as a script.
_TESTS_DIR = str(Path(__file__).resolve().parents[2])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from helpers import triple_state  # noqa: E402

TOL = dict(tolrel=1e-14, tolabs=1e-14)


def test_round_trip():
    rng = np.random.default_rng(2)
    for _ in range(5):
        r, v = rng.normal(size=3), rng.normal(size=3)
        r[0] = -abs(r[0]) if _ % 2 else abs(r[0])   # both branches of the square root
        u, w = ks_from_cartesian(r, v)
        assert abs(u[3] * w[0] - u[2] * w[1] + u[1] * w[2] - u[0] * w[3]) < 1e-15
        r_back, v_back = cartesian_from_ks(u, w)
        assert np.max(np.abs(r_back - r)) < 1e-15 and np.max(np.abs(v_back - v)) < 1e-14


def test_head_on_collision_orbit():
    m0, m1 = 1.0, 0.5
    M = m0 + m1
    y0 = np.array([-m1 / M, 0, 0, 0, 0, 0, m0 / M, 0, 0, 0, 0, 0.0])   # separation 1, at rest
    p = np.array([1.0, m0, m1])
    period = 2.0 * math.pi * math.sqrt(0.5 ** 3 / M)
    system = KSRegularizedSystem(2)
    t, states = system.integrate(y0, p, 0.0, 3 * period, period / 2, **TOL)
    separation = states[:, 6] - states[:, 0]
    # Contact at every half period, back at rest at separation 1 after each period.
    assert np.max(np.abs(separation[1::2])) < 1e-9
    assert np.max(np.abs(states[::2] - y0)) < 1e-13
    assert system.last_run_stats["accepted_steps"] < 100


def test_very_eccentric_kepler_orbit():
    m0, m1, e = 1.0, 0.5, 0.9999
    M = m0 + m1
    rel = np.array([1.0 + e, 0.0, 0.0, 0.0, math.sqrt(M * (1.0 - e) / (1.0 + e)), 0.0])
    y0 = np.concatenate([-m1 / M * rel, m0 / M * rel])
    p = np.array([1.0, m0, m1])
    period = 2.0 * math.pi / math.sqrt(M)
    system = KSRegularizedSystem(2)
    _, states = system.integrate(y0, p, 0.0, 20 * period, period, **TOL)
    plain = TidesSolver(make_nbody_mincseries(2), 12, 3, **TOL)
    _, plain_states = plain.solve(y0, p, 0.0, 20 * period, period)
    ks_error = np.max(np.abs(states - y0))
    plain_error = np.max(np.abs(plain_states - y0))
    print(f"e = 0.9999, 20 periods: KS {ks_error:.1e} ({system.last_run_stats['accepted_steps']} steps), "
          f"physical time {plain_error:.1e} ({plain.last_run_stats['accepted_steps']} steps)")
    assert ks_error < 1e-13
    assert system.last_run_stats["accepted_steps"] * 20 < plain.last_run_stats["accepted_steps"]


@pytest.mark.parametrize("pair", [(0, 1), (2, 1)])
def test_triple_agrees_with_plain_integration(pair):
    masses = [1.0, 0.5, 0.8]
    y0 = triple_state(masses, (1.0, 0.6, 0.3, 0.2, 0.1, 0.5), (8.0, 0.3, 0.1, 1.0, 0.4, 2.0))
    p = np.array([1.0, *masses])
    system = KSRegularizedSystem(3, pair=pair)
    _, states, ks_states = system.integrate(y0, p, 0.0, 200.0, 10.0, return_ks=True, **TOL)
    _, reference = TidesSolver(make_nbody_mincseries(3), 18, 4, **TOL).solve(y0, p, 0.0, 200.0, 10.0)
    E0 = compute_energy(y0, masses, 1.0)
    assert np.max(np.abs(states - reference)) < 1e-9
    assert np.max(np.abs(compute_energy(states, masses, 1.0) - E0)) < 1e-13 * abs(E0)
    assert np.max(np.abs(KSRegularizedSystem.bilinear(ks_states))) < 1e-13


def test_invalid_input_raises():
    with pytest.raises(ValueError, match="pair"):
        KSRegularizedSystem(3, pair=(1, 1))
    with pytest.raises(ValueError, match="pair"):
        KSRegularizedSystem(2, pair=(0, 2))
    with pytest.raises(ValueError, match="zero separation"):
        ks_from_cartesian([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
