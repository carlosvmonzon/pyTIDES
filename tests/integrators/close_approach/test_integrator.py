"""
tests/integrators/close_approach/test_integrator.py

``CloseApproachIntegrator`` (exotides/integrators/close_approach/integrator.py),
Jacobi coordinates with a binary regularised while very eccentric:

1. Jacobi -> KS -> Jacobi round trip (triple and 2+2 quadruple), with the
   regularised pair taken from its Jacobi vector.
2. Moderate eccentricity: no switch, and the plain Taylor integration in
   Jacobi coordinates.
3. Newtonian gravity, KS mode: a pair already beyond ``e_enter`` (e =
   0.99999) is regularised from the start (energy kept to ~1e-15 where the
   Jacobi integration loses 4e-10; the same result as
   ``KSRegularizedSystem``); a von Zeipel-Lidov-Kozai cycle up to
   1 - e ~ 3e-3 enters and leaves KS mode exactly at the thresholds, with
   outputs on the grid, agreement with the Jacobi and KS integrations and a
   better energy; integrating it backwards returns to the initial state; in
   a 2+2 quadruple, the eccentric binary is the one regularised; with both
   binaries eccentric, the second one waits and is regularised as soon as
   the first one leaves.
4. Other physics, Sundman mode: with an oblate body and e = 0.95, a better
   energy than the Jacobi integration in three times fewer steps, and the
   same trajectory; with EIH relativity, a ZLK cycle in and out of the
   Sundman mode agrees with the Jacobi integration.
5. Invalid input raises.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from exotides.analysis.secular import SecularTriple
from exotides.core import TidesSolver
from exotides.forces import Force, make_nbody_mincseries
from exotides.integrators.close_approach import CloseApproachIntegrator, KSRegularizedSystem
from exotides.zonal import zonal_potential_energy
from exotides.jacobi import JacobiTransform, make_jacobi_mincseries

# tests/ on sys.path for the shared helpers package, also when this file runs as a script.
_TESTS_DIR = str(Path(__file__).resolve().parents[2])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from helpers import kepler_state, triple_state  # noqa: E402

TOL = dict(tolrel=1e-14, tolabs=1e-14)
MASSES = [1.0, 0.5, 1.0]
P_IN = 2.0 * math.pi / math.sqrt(1.5)      # inner period for a = 1


def triple(e, i=0.0, i_out=math.radians(60.0), mean_anomaly=math.pi):
    """Inner binary (1, 0.5) at a = 1, third body of mass 1 at a = 10."""
    return triple_state(MASSES, (1.0, e, i, 0.0, 0.0, mean_anomaly), (10.0, 0.0, i_out, 0.0, 0.0, 1.0))


def zlk_triple():
    y0 = triple(0.1, i=math.radians(89.5), i_out=0.0, mean_anomaly=0.0)
    tend = 2.0 * SecularTriple.zlk_timescale(SecularTriple.params(MASSES, 1.0, 10.0))
    return y0, tend, tend / 400


def quadruple(e_a, e_b):
    """2+2 quadruple: binary A (1, 0.5) at a = 1, binary B (0.8, 0.4) at a = 0.5, 12 apart."""
    masses = [1.0, 0.5, 0.8, 0.4]
    tr = JacobiTransform.from_tree(masses, ((0, 1), (2, 3)))
    W = np.zeros(24)
    W[6:12] = np.concatenate(kepler_state(1.5, 1.0, e_a, 0.3, 0.2, 0.1, 2.0))
    W[12:18] = np.concatenate(kepler_state(1.2, 0.5, e_b, 1.2, 0.5, 0.4, 3.0))
    W[18:24] = np.concatenate(kepler_state(2.7, 12.0, 0.1, 0.2, 0.0, 0.0, 0.5))
    return tr, tr.to_barycentric(W)


def energy_error(tr, states, oblateness=None):
    energy = tr.energy(tr.to_jacobi(states), 1.0)
    if oblateness:
        energy = energy + zonal_potential_energy(states, MASSES, 1.0, oblateness)
    return np.max(np.abs(energy / energy[0] - 1.0))


def jacobi_run(tr, y0, p, tend, dt, series=None):
    """Plain Taylor integration in Jacobi coordinates, barycentric output."""
    solver = TidesSolver(series or make_jacobi_mincseries(tr), 18, len(p), error_groups=tr.error_groups(), **TOL)
    _, states = solver.solve(tr.to_jacobi(y0), p, 0.0, tend, dt)
    return tr.to_barycentric(states), solver.last_run_stats["accepted_steps"]


def test_round_trip_through_ks():
    tr = JacobiTransform.from_tree(MASSES, ((0, 1), 2))
    mode = CloseApproachIntegrator(tr).regularised_mode((0, 1))
    assert mode.name == "ks"
    W = tr.to_jacobi(triple(0.999, i=0.4, mean_anomaly=0.01))
    Y = mode.enter(W, 3.0)
    assert Y[mode.t_index] == 3.0
    assert abs(KSRegularizedSystem.bilinear(Y)[0]) < 1e-15
    assert abs(mode.eccentricity(Y) - 0.999) < 1e-9
    back = mode.leave(Y)
    for k in range(1, 3):
        scale = np.max(np.abs(W[6 * k:6 * k + 6]))
        assert np.max(np.abs(back[6 * k:6 * k + 6] - W[6 * k:6 * k + 6])) < 1e-14 * scale

    tr, y = quadruple(0.2, 0.9)
    integrator = CloseApproachIntegrator(tr)
    assert [(i, j) for _, i, j in integrator.candidates] == [(0, 1), (2, 3)]
    mode = integrator.regularised_mode((2, 3))
    W = tr.to_jacobi(y)
    back = mode.leave(mode.enter(W, 0.0))
    for k in range(1, 4):
        scale = np.max(np.abs(W[6 * k:6 * k + 6]))
        assert np.max(np.abs(back[6 * k:6 * k + 6] - W[6 * k:6 * k + 6])) < 1e-14 * scale


def test_moderate_eccentricity_is_plain_jacobi():
    tr = JacobiTransform.from_tree(MASSES, ((0, 1), 2))
    y0 = triple(0.3)
    integrator = CloseApproachIntegrator(tr, **TOL)
    t, states = integrator.integrate(y0, 0.0, 20 * P_IN, 2 * P_IN)
    reference, steps = jacobi_run(tr, y0, integrator.p, 20 * P_IN, 2 * P_IN)
    assert integrator.switches == [] and integrator.last_run_stats["regularised_steps"] == 0
    assert integrator.last_run_stats["jacobi_steps"] == steps
    assert np.array_equal(states[0], y0)
    assert np.max(np.abs(states - reference)) < 1e-15 * np.max(np.abs(reference))


def test_extreme_pair_starts_in_ks():
    tr = JacobiTransform.from_tree(MASSES, ((0, 1), 2))
    y0 = triple(0.99999)
    tend, dt = 100 * P_IN, 10 * P_IN
    integrator = CloseApproachIntegrator(tr, **TOL)
    _, states = integrator.integrate(y0, 0.0, tend, dt)
    assert integrator.method == "ks"
    assert [(s["time"], s["to"], s["pair"]) for s in integrator.switches] == [(0.0, "ks", (0, 1))]
    jacobi, steps = jacobi_run(tr, y0, integrator.p, tend, dt)
    _, ks = KSRegularizedSystem(3).integrate(y0, integrator.p, 0.0, tend, dt, **TOL)
    errors = energy_error(tr, states), energy_error(tr, jacobi)
    print(f"e = 0.99999: energy error {errors[0]:.1e} ({integrator.last_run_stats['regularised_steps']} steps), "
          f"Jacobi {errors[1]:.1e} ({steps} steps)")
    assert errors[0] < 1e-13 and errors[0] < errors[1] / 1000.0
    assert np.max(np.abs(states - ks)) < 1e-11


def test_names_of_cores_pass_through_ks():
    """``use_numba="scalar"``/``"vectorized"`` reach both modes and do not change the results."""
    tr = JacobiTransform.from_tree(MASSES, ((0, 1), 2))
    y0 = triple(0.99999)
    runs = [CloseApproachIntegrator(tr, use_numba=u, **TOL).integrate(y0, 0.0, 2 * P_IN, P_IN)[1]
            for u in (None, "scalar", "vectorized")]
    assert np.array_equal(runs[0], runs[1]) and np.array_equal(runs[0], runs[2])
    with pytest.raises(ValueError, match="use_numba"):
        CloseApproachIntegrator(tr, use_numba="vectorised")


def test_zlk_switches_in_and_out():
    tr = JacobiTransform.from_tree(MASSES, ((0, 1), 2))
    y0, tend, dt = zlk_triple()
    integrator = CloseApproachIntegrator.from_tree(MASSES, ((0, 1), 2), e_enter=0.99, e_leave=0.98, **TOL)
    t, states = integrator.integrate(y0, 0.0, tend, dt)
    assert np.array_equal(t, np.arange(401) * dt)
    for switch in integrator.switches:
        print(switch)
    assert [s["to"] for s in integrator.switches] == ["ks", "jacobi"]
    assert abs(integrator.switches[0]["eccentricity"] - 0.99) < 1e-9
    assert abs(integrator.switches[1]["eccentricity"] - 0.98) < 1e-9
    stats = integrator.last_run_stats
    assert 0 < stats["regularised_time"] < tend / 5 and stats["regularised_steps"] > 0

    jacobi, steps = jacobi_run(tr, y0, integrator.p, tend, dt)
    _, ks = KSRegularizedSystem(3).integrate(y0, integrator.p, 0.0, tend, dt, **TOL)
    errors = energy_error(tr, states), energy_error(tr, jacobi)
    assert energy_error(tr, ks) < 1e-12
    print(f"ZLK: energy error {errors[0]:.1e}, Jacobi {errors[1]:.1e}; "
          f"steps {stats['jacobi_steps']} + {stats['regularised_steps']} vs {steps}")
    assert errors[0] < errors[1]
    assert np.max(np.abs(states - jacobi)) < 1e-8
    assert np.max(np.abs(states - ks)) < 1e-7

    # Backwards, over the same peak, to the initial state.
    _, back = integrator.integrate(states[-1], tend, 0.0, -100 * dt)
    assert [s["to"] for s in integrator.switches] == ["ks", "jacobi"]
    difference = np.max(np.abs(back[-1] - y0))
    print(f"forward-backward over the ZLK peak: {difference:.1e}")
    assert difference < 5e-8          # ~5e-9: the phase error of ~950 inner orbits
    # With the default thresholds (0.9 and 0.85) the binary is regularised
    # earlier, which keeps the energy better still.
    default = CloseApproachIntegrator(tr, **TOL)
    _, states = default.integrate(y0, 0.0, tend, dt)
    assert default.switches[0]["to"] == "ks" and abs(default.switches[0]["eccentricity"] - 0.9) < 1e-9
    assert energy_error(tr, states) < errors[0]


def test_quadruple_regularises_the_eccentric_binary():
    tr, y0 = quadruple(0.3, 0.995)
    P_B = 2.0 * math.pi * math.sqrt(0.5 ** 3 / 1.2)
    integrator = CloseApproachIntegrator(tr, **TOL)
    _, states = integrator.integrate(y0, 0.0, 20 * P_B, 5 * P_B)
    assert [(s["to"], s["pair"]) for s in integrator.switches] == [("ks", (2, 3))]
    _, ks = KSRegularizedSystem(4, pair=(2, 3)).integrate(y0, integrator.p, 0.0, 20 * P_B, 5 * P_B, **TOL)
    assert np.max(np.abs(states - ks)) < 1e-11


def test_second_eccentric_binary_waits_for_its_turn():
    """Binary A circularises (radial damping) and leaves; binary B, above e_enter all along, follows it."""
    def damping(t, pos, vel, mu, q):
        r = [pos[1][c] - pos[0][c] for c in range(3)]
        v = [vel[1][c] - vel[0][c] for c in range(3)]
        s = q[0] * sum(a * b for a, b in zip(r, v)) / sum(a * a for a in r)
        return [[0.5 * s * x for x in r], [-0.5 * s * x for x in r], [0.0] * 3, [0.0] * 3]

    tr = JacobiTransform.from_tree([0.5] * 4, ((0, 1), (2, 3)))
    W = np.zeros(24)
    W[6:12] = np.concatenate(kepler_state(1.0, 1.0, 0.97, 0.0, 0.0, 0.0, math.pi))
    W[12:18] = np.concatenate(kepler_state(1.0, 1.0, 0.95, 0.0, 0.0, 0.0, math.pi))
    W[18:24] = np.concatenate(kepler_state(2.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    y0 = tr.to_barycentric(W)
    integrator = CloseApproachIntegrator(tr, forces=[Force(damping, [0.05])], **TOL)
    t, states = integrator.integrate(y0, 0.0, 40.0, 1.0)

    assert [(s["to"], s["pair"]) for s in integrator.switches] == [
        ("sundman", (0, 1)), ("jacobi", (0, 1)), ("sundman", (2, 3))]
    leave, enter = integrator.switches[1:]
    assert 0.0 < leave["time"] < 40.0 and enter["time"] == leave["time"]
    assert abs(leave["eccentricity"] - integrator.e_leave) < 1e-9
    assert enter["eccentricity"] > integrator.e_enter
    assert integrator.last_run_stats["jacobi_steps"] == 0
    assert np.array_equal(t, np.arange(41.0))
    series = make_nbody_mincseries(4, forces=[Force(damping, [0.05])], orbits=tr.orbits)
    solver = TidesSolver(series, 24, len(integrator.p), error_groups=tr.error_groups(), **TOL)
    _, reference = solver.solve(tr.to_jacobi(y0), integrator.p, 0.0, 40.0, 1.0)
    assert np.max(np.abs(states - tr.to_barycentric(reference))) < 1e-8


def test_oblate_body_sundman_mode():
    tr = JacobiTransform.from_tree(MASSES, ((0, 1), 2))
    oblateness = {0: {"J2": 1e-3, "radius": 1e-4}}
    y0 = triple(0.95, i=0.3)
    tend, dt = 100 * P_IN, 10 * P_IN
    integrator = CloseApproachIntegrator(tr, oblateness=oblateness, **TOL)
    _, states = integrator.integrate(y0, 0.0, tend, dt)
    assert integrator.method == "sundman" and len(integrator.p) == 4 + 5
    assert [(s["time"], s["to"]) for s in integrator.switches] == [(0.0, "sundman")]
    series = make_nbody_mincseries(3, oblate=[0], orbits=tr.orbits)
    jacobi, steps = jacobi_run(tr, y0, integrator.p, tend, dt, series=series)
    errors = energy_error(tr, states, oblateness), energy_error(tr, jacobi, oblateness)
    regularised = integrator.last_run_stats["regularised_steps"]
    print(f"J2, e = 0.95: energy error {errors[0]:.1e} ({regularised} steps), Jacobi {errors[1]:.1e} ({steps} steps)")
    assert errors[0] < errors[1] and 3 * regularised < steps
    assert np.max(np.abs(states - jacobi)) < 1e-8


def test_relativistic_zlk_sundman_mode():
    tr = JacobiTransform.from_tree(MASSES, ((0, 1), 2))
    y0, tend, dt = zlk_triple()
    physics = dict(physics="eih", speed_of_light=1e4)
    integrator = CloseApproachIntegrator(tr, e_enter=0.99, e_leave=0.98, **physics, **TOL)
    _, states = integrator.integrate(y0, 0.0, tend, 40 * dt)
    assert [s["to"] for s in integrator.switches] == ["sundman", "jacobi"]
    jacobi, steps = jacobi_run(tr, y0, integrator.p, tend, 40 * dt,
                               series=make_nbody_mincseries(3, relativity="eih", orbits=tr.orbits))
    stats = integrator.last_run_stats
    difference = np.max(np.abs(states - jacobi))
    print(f"EIH ZLK: max |unified - Jacobi| {difference:.1e}; steps {stats['jacobi_steps']} + "
          f"{stats['regularised_steps']} vs {steps}")
    assert difference < 1e-7
    assert stats["jacobi_steps"] + stats["regularised_steps"] < steps


def test_invalid_input_raises():
    tr = JacobiTransform.from_tree(MASSES, ((0, 1), 2))
    with pytest.raises(ValueError):
        CloseApproachIntegrator(tr, e_enter=0.9, e_leave=0.95)
    with pytest.raises(ValueError):
        CloseApproachIntegrator(tr, error_groups=[[0, 1, 2]])
    with pytest.raises(ValueError):
        CloseApproachIntegrator(tr, physics="eih")
    with pytest.raises(ValueError):
        CloseApproachIntegrator(tr, physics="2pn", speed_of_light=1e4)
    with pytest.raises(ValueError):
        CloseApproachIntegrator(tr).integrate(triple(0.3), 0.0, 1.0, 0.3)


if __name__ == "__main__":
    test_round_trip_through_ks()
    test_moderate_eccentricity_is_plain_jacobi()
    test_extreme_pair_starts_in_ks()
    test_zlk_switches_in_and_out()
    test_quadruple_regularises_the_eccentric_binary()
    test_second_eccentric_binary_waits_for_its_turn()
    test_oblate_body_sundman_mode()
    test_relativistic_zlk_sundman_mode()
