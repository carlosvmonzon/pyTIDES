"""
tests/core/test_events.py

Verification for zero-crossing event detection (exotides.events, and the
``events``/``last_events`` parameter of ``exotides.core.TidesSolver.solve``) --
ported from the original C TIDES library's ``doubEVENTS.c``/
``mpfrEVENTS.c`` subsystem.

Checks:
1. Terminal collision event from genuine orbital instability: two
   closely-spaced, eccentric ~8-Jupiter-mass planets around one star
   (units: solar masses, AU, G=4*pi**2, so periods come out in years).
   Their mutual perturbation closes a real physical gap (radii are actual
   solar/Jupiter radii, not inflated) within a few years. The system is
   built with ``HierarchicalSystem.add_body`` and through the
   "star_two_planets" template, which give the same initial state. The
   colliding bodies are printed by name, not plotted.
2. Grazing collisions: the distance dips below the contact radius and comes
   back within one Taylor step, so its sign is the same at both ends of the
   step. The contact is found from any phase of the orbit, at the time given
   by Kepler's equation, down to a relative depth of 1e-7, and a pericentre
   just outside the contact radius does not fire. (In higher precision, see
   tests/integrators/test_doubledouble.py.)
3. Non-terminal events: both crossings of a dip are recorded, or only one
   of them with ``direction``, forwards and backwards in time.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from exotides.core import TidesSolver
from exotides.orbital import HierarchicalSystem
from exotides.hierarchy import HierarchicalSystemTemplates
from exotides.nbody import nbody_mincseries
from exotides.events import Event, all_pairs_collision_events, collision_event

# tests/ on sys.path for the shared helpers package, also when this file runs as a script.
_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from helpers import assert_single_terminal_collision  # noqa: E402

G_AU_MSUN_YR = 4.0 * math.pi ** 2
M_JUP = 9.543e-4      # Jupiter mass, in solar masses
R_SUN = 0.00465047    # 1 solar radius, in AU
R_JUP = 0.00046732    # 1 Jupiter radius, in AU

# Two ~8-Jupiter-mass planets a=1.0/1.03 AU apart, eccentric and mutually
# inclined -- close enough (a handful of mutual Hill radii) that their
# perturbation is strongly chaotic rather than a stable, slowly-precessing
# pair. Found empirically: this configuration collides at t~4.27 yr --
# deliberately picked to collide fast (a couple of orbits in, not a couple
# dozen): the collision *time* of a chaotic instability is itself
# chaos-sensitive to floating-point-level changes in how the initial
# condition is computed (verified stable to 1e-13 here across
# tolrel/tolabs from 1e-12 to 1e-14, and identical between the add_body and
# template construction paths), so picking a configuration that collides
# within the first couple of Lyapunov times keeps the test robust to
# legitimate, tiny numerical changes elsewhere in the package -- a wider
# separation that only collides after dozens of chaotic orbits does not.
MASSES = [1.0, 8.0 * M_JUP, 8.0 * M_JUP]
RADII = [R_SUN, R_JUP, R_JUP]
P1_ELEMENTS = {"a": 1.00, "e": 0.30, "i": 0.00, "lan": 0.0, "aop": 0.0, "ta": 0.0}
P2_ELEMENTS = {"a": 1.03, "e": 0.30, "i": 0.05, "lan": 0.3, "aop": 0.2, "ta": 0.0}
TEND = 50.0  # years -- generous margin past the ~4.27 yr collision


def _build_unstable_two_planets():
    system = HierarchicalSystem(G=G_AU_MSUN_YR)
    system.add_body("Star", mass=MASSES[0])
    system.add_body("P1", mass=MASSES[1], parent_name="Star", elements=P1_ELEMENTS)
    system.add_body("P2", mass=MASSES[2], parent_name="Star", elements=P2_ELEMENTS)
    return system.generate()


def _make_solver(v_init, p_init):
    return TidesSolver(
        mincseries_func=nbody_mincseries, nvar=len(v_init), npar=len(p_init),
        tolrel=1e-13, tolabs=1e-13, maxord=24, minord=8,
    )


def test_unstable_two_planets_collision():
    """The same system from ``HierarchicalSystem.add_body`` and from the ``star_two_planets`` template, up to its collision."""
    v_init, p_init, nodes = _build_unstable_two_planets()
    v_template, p_template, _ = HierarchicalSystemTemplates.initial_conditions(
        "star_two_planets", MASSES, elements={0: None, 1: P1_ELEMENTS, 2: P2_ELEMENTS}, G=G_AU_MSUN_YR,
    )
    assert np.array_equal(v_init, v_template) and np.array_equal(p_init, p_template)

    solver = _make_solver(v_init, p_init)
    period1 = 2.0 * math.pi * math.sqrt(1.0 ** 3 / MASSES[0])  # P1's own period, ~1 yr
    t_hist, states = solver.solve(v_init, p_init, tini=0.0, tend=TEND, dt=period1 / 50.0,
                                  events=all_pairs_collision_events(3, RADII))
    return assert_single_terminal_collision(solver, t_hist, states, RADII, TEND, label="two planets", nodes=nodes)


ECC = 0.6                       # relative orbit with a = mu = 1, period 2 pi
KEPLER_P = [1.0, 1.0, 0.0]      # G and masses: the second body is a test particle


def _kepler_solver(tol, **kwargs):
    return TidesSolver(nbody_mincseries, 12, 3, tolrel=tol, tolabs=tol, **kwargs)


def _from_apocentre():
    """State at apocentre (t = 0; pericentre at t = pi)."""
    return np.array([0.0] * 6 + [1.0 + ECC, 0.0, 0.0, 0.0, math.sqrt((1.0 - ECC) / (1.0 + ECC)), 0.0])


def _contact_half_width(radius):
    """Time from the crossing of r = radius to pericentre (Kepler's equation)."""
    E = math.acos((1.0 - radius) / ECC)
    return E - ECC * math.sin(E)


@pytest.mark.parametrize("depth", [1e-1, 1e-3, 1e-5, 1e-7])
def test_grazing_collision_is_found(depth):
    radius = (1.0 - ECC) / (1.0 - depth)
    contact = math.pi - _contact_half_width(radius)
    for order_rule in ("jorba-zou", "tides"):
        for phase in np.linspace(0.0, 2.0, 12):
            solver = _kepler_solver(1e-13, order_rule=order_rule)
            y = _from_apocentre()
            if phase > 0.0:
                y = solver.solve(y, KEPLER_P, 0.0, phase, phase)[1][-1]
            t, _ = solver.solve(y, KEPLER_P, phase, 4.0, 4.0, events=[collision_event(0, 1, radius, 0.0)])
            assert len(solver.last_events) == 1, f"{order_rule}: contact missed from phase {phase}"
            assert t[-1] == solver.last_events[0]["time"]
            # dr/dt -> 0 at a grazing contact: the error of the distance is
            # magnified in the time by up to ~1/sqrt(depth).
            assert abs(t[-1] - contact) < 1e-11 / math.sqrt(depth)


def test_near_miss_does_not_fire():
    for gap in (1e-1, 1e-3, 1e-7):
        for phase in np.linspace(0.0, 2.0, 12):
            solver = _kepler_solver(1e-13)
            y = _from_apocentre()
            if phase > 0.0:
                y = solver.solve(y, KEPLER_P, 0.0, phase, phase)[1][-1]
            t, _ = solver.solve(y, KEPLER_P, phase, 4.0, 4.0,
                                events=[collision_event(0, 1, (1.0 - ECC) * (1.0 - gap), 0.0)])
            assert solver.last_events == [] and t[-1] == 4.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_both_crossings_of_a_dip_are_recorded(sign):
    """Non-terminal events: entry and exit, filtered by direction, forwards and backwards in time."""
    radius = (1.0 - ECC) / (1.0 - 1e-4)
    half = _contact_half_width(radius)

    def gap(_, v):
        return math.sqrt(sum((v[6 + c] - v[c]) ** 2 for c in range(3))) - radius

    events = [Event(gap, terminal=False, direction=d, name=str(d)) for d in (0, 1, -1)]
    solver = _kepler_solver(1e-13)
    solver.solve(_from_apocentre(), KEPLER_P, 0.0, sign * 4.0, sign * 4.0, events=events)
    times = {d: [hit["time"] for hit in solver.last_events if hit["name"] == str(d)] for d in (0, 1, -1)}
    entry, leave = sign * (math.pi - half), sign * (math.pi + half)
    # "Rising" and "falling" are along the integration, whatever its sign.
    for direction, expected in ((0, [entry, leave]), (1, [leave]), (-1, [entry])):
        assert len(times[direction]) == len(expected)
        assert np.allclose(times[direction], expected, rtol=0.0, atol=1e-9)


def main():
    test_unstable_two_planets_collision()
    for depth in (1e-1, 1e-3, 1e-5, 1e-7):
        test_grazing_collision_is_found(depth)
    test_near_miss_does_not_fire()
    for sign in (1.0, -1.0):
        test_both_crossings_of_a_dip_are_recorded(sign)
    print("All event-detection checks passed.")


if __name__ == "__main__":
    main()
