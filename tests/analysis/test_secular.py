"""
tests/analysis/test_secular.py

Doubly averaged hierarchical triple (exotides/analysis/secular.py). Its
Hamiltonian is checked against quadrature in test_secular_hierarchy.py, of
which the triple is a particular case:

1. Test-particle quadrupole ZLK cycle: maximum eccentricity
   sqrt(1 - 5/3 cos^2 i0); energy, total angular momentum and the
   constraints e.j = 0, e^2 + j^2 = 1 kept to round-off.
2. The 1PN term alone advances the pericentre at the general-relativistic
   rate 3 (G M12)^(3/2) / (c^2 a1^(5/2) (1 - e1^2)).
3. A ZLK cycle against the direct three-body integration (a2/a1 = 10):
   maximum eccentricity and its time agree to the size of the short-term
   terms the double average leaves out (~ (a1/a2)^(3/2)), also when the J2
   of the star quenches the cycle.
4. Elements <-> vectors round trip.
5. Singly averaged model: its inner-averaged terms against quadrature over
   the inner orbit, conservation of energy and angular momentum, and the
   evection of a moon perturbed by the star of its planet: the oscillation
   of the (smoothed) eccentricity of the direct integration has the
   amplitude of the singly averaged model, which the double average lacks.
6. J2: the averaged term against quadrature of the exact potential, for
   tilted axes; the node and pericentre rates of j2_secular_rates; energy
   and the angular momentum along the common axis conserved in both models,
   with the octupole and 1PN terms.
7. Validity: a warning for each limit exceeded, none for a sound triple,
   and the doubly averaged model indeed wrong where it warns.
"""

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from exotides.core import TidesSolver
from exotides.forces import make_nbody_mincseries
from exotides.zonal import append_zonal_params, zonal_potential_energy, j2_secular_rates
from exotides.analysis.secular import (VALIDITY_LIMITS, SecularTriple, SinglyAveragedTriple, elements_from_vectors,
                              secular_hamiltonian, singly_averaged_potential, vectors_from_elements)

# tests/ on sys.path for the shared helpers package, also when this file runs as a script.
_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from helpers import inner_eccentricity, kepler_state, orbit_samples, triple_state  # noqa: E402


def test_quadrupole_test_particle_cycle():
    system = SecularTriple(octupole=False)
    p = SecularTriple.params([1.0, 1e-6, 1.0], 1.0, 20.0)
    i0 = math.radians(65.0)
    y0 = SecularTriple.state((1e-3, i0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
    tk = SecularTriple.zlk_timescale(p)
    t, Y = system.integrate(y0, p, 0.0, 10 * tk, tk / 50, tolrel=1e-14, tolabs=1e-14)
    e1 = np.linalg.norm(Y[:, 3:6], axis=1)
    print(f"ZLK: e_max {e1.max():.6f}, {system.solver.last_run_stats['accepted_steps']} steps for 10 t_ZLK")
    assert abs(e1.max() - math.sqrt(1.0 - 5.0 / 3.0 * math.cos(i0) ** 2)) < 1e-4
    H = np.array([system.energy(y, p) for y in Y])
    L = np.array([SecularTriple.angular_momentum(y, p) for y in Y])
    assert np.max(np.abs(H - H[0])) < 1e-13 * abs(H[0]) and np.max(np.abs(L - L[0])) < 1e-14 * np.linalg.norm(L[0])
    assert np.max(np.abs(np.sum(Y[:, 0:3] * Y[:, 3:6], axis=1))) < 1e-14
    assert np.max(np.abs(np.sum(Y[:, 0:6] ** 2, axis=1) - 1.0)) < 1e-14


def test_relativistic_precession_rate():
    system = SecularTriple(octupole=False, relativity=True)
    G, M12, a1, c, e = 1.0, 1.5, 1.0, 50.0, 0.6
    p = SecularTriple.params([1.0, 0.5, 1e-12], a1, 100.0, G=G, c=c)
    y0 = SecularTriple.state((e, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
    rate = 3.0 * (G * M12) ** 1.5 / (c * c * a1 ** 2.5 * (1.0 - e * e))
    t, Y = system.integrate(y0, p, 0.0, 1.0 / rate, 0.1 / rate, tolrel=1e-14, tolabs=1e-14)
    angle = np.unwrap(np.arctan2(Y[:, 4], Y[:, 3]))
    assert np.max(np.abs(angle - rate * t)) < 1e-8


def test_elements_round_trip():
    for elements in [(0.3, 0.4, 1.0, 2.0), (0.7, 2.5, -1.2, 0.3), (0.05, 1.2, 3.0, -2.9)]:
        j, e_vec = vectors_from_elements(*elements)
        back = elements_from_vectors(j, e_vec)
        assert abs(back[0] - elements[0]) < 1e-14 and abs(back[1] - elements[1]) < 1e-14
        for k in (2, 3):
            assert abs(math.remainder(back[k] - elements[k], 2 * math.pi)) < 1e-13


def test_singly_averaged_terms_match_quadrature():
    rng = np.random.default_rng(5)
    G, m0, m1, m2, a1 = 1.0, 1.0, 0.4, 0.7, 1.0
    M12 = m0 + m1
    mu1 = m0 * m1 / M12
    p = [G, m0, m1, m2, a1, 0.0, 0.0]
    for _ in range(3):
        inner = (rng.uniform(0.0, 0.8), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi))
        r2 = 7.0 * rng.normal(size=3)
        r1, w1 = orbit_samples(a1, *inner, n=512)
        R1, R2 = np.linalg.norm(r1, axis=1), np.linalg.norm(r2)
        cos = r1 @ r2 / (R1 * R2)
        quad = np.sum(w1 * -G * mu1 * m2 * R1 ** 2 / R2 ** 3 * 0.5 * (3 * cos ** 2 - 1))
        octu = np.sum(w1 * -G * mu1 * m2 * (m0 - m1) / M12 * R1 ** 3 / R2 ** 4 * 0.5 * (5 * cos ** 3 - 3 * cos))
        y = SinglyAveragedTriple.state(inner, r2, np.zeros(3))
        phi_quad = singly_averaged_potential(y, p, octupole=False)
        phi_oct = singly_averaged_potential(y, p, octupole=True) - phi_quad
        assert abs(phi_quad - quad) < 1e-12 * abs(quad)
        assert abs(phi_oct - octu) < 1e-12 * abs(octu)


def test_singly_averaged_evection():
    masses = [1e-3, 1e-5, 1.0]   # planet and moon inside, the star outside
    m0, m1, m2 = masses
    M12, M = m0 + m1, m0 + m1 + m2
    a1, a2, e1_0, i0 = 0.01, 1.0, 0.05, 0.1
    T1 = 2.0 * math.pi * math.sqrt(a1 ** 3 / M12)
    T2 = 2.0 * math.pi * math.sqrt(a2 ** 3 / M)
    per_orbit = 40
    dt = T1 / per_orbit
    tend = int(round(3 * T2 / dt)) * dt
    outer = (a2, 0.0, 0.0, 0.0, 0.0, 0.0)
    state = triple_state(masses, (a1, e1_0, i0, 0.0, 0.0, 0.0), outer)
    solver = TidesSolver(make_nbody_mincseries(3), 18, 4, tolrel=1e-12, tolabs=1e-12,
                         error_groups=[list(range(3 * k, 3 * k + 3)) for k in range(6)])
    _, S = solver.solve(state, np.array([1.0, *masses]), 0.0, tend, dt)
    e_vec = inner_eccentricity(S, masses)
    # Remove the short-period terms (the variation, at twice the synodic
    # frequency) with a running mean over one inner orbit.
    kernel = np.ones(per_orbit) / per_orbit
    smooth = np.stack([np.convolve(e_vec[:, c], kernel, mode="valid") for c in range(3)], axis=1)
    swing_direct = np.ptp(np.linalg.norm(smooth, axis=1))

    p = SecularTriple.params(masses, a1, a2)
    single = SinglyAveragedTriple(octupole=True)
    _, Ys = single.integrate(SinglyAveragedTriple.state((e1_0, i0, 0.0, 0.0), *kepler_state(M, *outer)), p, 0.0, tend, dt,
                             tolrel=1e-12, tolabs=1e-12)
    double = SecularTriple(octupole=True)
    _, Yd = double.integrate(SecularTriple.state((e1_0, i0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)), p, 0.0, tend, dt,
                             tolrel=1e-12, tolabs=1e-12)
    swing_single = np.ptp(np.linalg.norm(Ys[:, 3:6], axis=1))
    swing_double = np.ptp(np.linalg.norm(Yd[:, 3:6], axis=1))
    print(f"eccentricity swing over 3 outer orbits: direct {swing_direct:.5f} "
          f"({solver.last_run_stats['accepted_steps']} steps), singly averaged {swing_single:.5f} "
          f"({single.solver.last_run_stats['accepted_steps']} steps), doubly averaged {swing_double:.5f}")
    assert abs(swing_single / swing_direct - 1.0) < 0.1
    assert swing_double < 0.1 * swing_direct

    H = np.array([single.energy(y, p) for y in Ys])
    L = np.array([SinglyAveragedTriple.angular_momentum(y, p) for y in Ys])
    assert np.max(np.abs(H - H[0])) < 1e-13 * abs(H[0])
    assert np.max(np.abs(L - L[0])) < 1e-13 * np.linalg.norm(L[0])


OBLATE = {0: {"J2": 2e-3, "radius": 0.05, "axis": [0.3, -0.5, 0.8]},
          1: {"J2": 5e-3, "radius": 0.03, "i": 0.7, "lan": 2.0}}


def test_j2_term_matches_quadrature():
    G, masses, a1 = 1.3, [1.0, 0.4, 0.0], 1.0
    p = SecularTriple.params(masses, a1, 20.0, G=G, oblateness=OBLATE)
    for inner in ((0.0, 0.3, 0.0, 1.0), (0.6, 1.2, 0.4, -2.0), (0.8, 2.6, 3.0, 0.5)):
        r, w = orbit_samples(a1, *inner, n=1024)
        states = np.zeros((len(r), 12))
        states[:, 6:9] = r
        expected = np.sum(w * zonal_potential_energy(states, masses[:2], G, OBLATE))
        y = SecularTriple.state(inner, (0.1, 0.0, 0.0, 0.0))
        term = secular_hamiltonian(y, p, oblate=(0, 1)) - secular_hamiltonian(y, p)
        assert abs(term - expected) < 1e-12 * abs(expected)
        y = SinglyAveragedTriple.state(inner, [20.0, 0.0, 0.0], [0.0, 0.2, 0.0])
        term = singly_averaged_potential(y, p, oblate=(0, 1)) - singly_averaged_potential(y, p)
        assert abs(term - expected) < 1e-12 * abs(expected)


def test_outer_j2_term_matches_quadrature():
    masses, a2 = [1.0, 0.4, 0.7], 9.0
    outer = (0.4, 0.9, 0.3, 1.0)
    oblateness = {0: OBLATE[0], 2: OBLATE[1]}
    p = SecularTriple.params(masses, 1.0, a2, oblateness=oblateness)
    r, w = orbit_samples(a2, *outer, n=1024)
    # Leading order in a1/a2: the outer body sees each oblate body at the barycentre of the pair.
    states = np.zeros((len(r), 12))
    states[:, 6:9] = r
    expected = np.sum(w * (zonal_potential_energy(states, [masses[0], masses[2]], 1.0, {0: OBLATE[0]})
                           + zonal_potential_energy(states, [masses[0] + masses[1], masses[2]], 1.0, {1: OBLATE[1]})))
    inner = (0.2, 0.0, 0.0, 0.0)
    y = SecularTriple.state(inner, outer)
    pair = SecularTriple.params(masses, 1.0, 1e9, oblateness=oblateness)     # inner orbit alone
    term = (secular_hamiltonian(y, p, oblate=(0, 2)) - secular_hamiltonian(y, p)
            - secular_hamiltonian(y, pair, oblate=(0, 2)) + secular_hamiltonian(y, pair))
    assert abs(term - expected) < 1e-9 * abs(expected)
    single = [singly_averaged_potential(SinglyAveragedTriple.state(inner, x, np.zeros(3)), p, oblate=(0, 2))
              - singly_averaged_potential(SinglyAveragedTriple.state(inner, x, np.zeros(3)), p) for x in r]
    total = secular_hamiltonian(y, p, oblate=(0, 2)) - secular_hamiltonian(y, p)
    assert abs(np.sum(w * single) - total) < 1e-12 * abs(total)


def test_j2_precession_rates():
    oblateness = {0: {"J2": 1e-3, "radius": 0.05}}
    system = SecularTriple(octupole=False, oblate=oblateness)
    e, i = 0.3, 0.8
    p = SecularTriple.params([1.0, 0.2, 1e-14], 1.0, 1e3, oblateness=oblateness)
    node_rate, aop_rate = j2_secular_rates(1.2, 1.0, e, i, 1e-3, 0.05)
    t, Y = system.integrate(SecularTriple.state((e, i, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)), p,
                            0.0, 1.0 / abs(node_rate), 0.1 / abs(node_rate), tolrel=1e-14, tolabs=1e-14)
    elements = np.array([SecularTriple.elements(y)[0] for y in Y])
    assert np.max(np.abs(elements[:, 0] - e)) < 1e-13 and np.max(np.abs(elements[:, 1] - i)) < 1e-13
    assert np.max(np.abs(np.unwrap(elements[:, 2]) - aop_rate * t)) < 1e-8
    assert np.max(np.abs(np.unwrap(elements[:, 3]) - node_rate * t)) < 1e-8


def test_j2_conservation():
    axis = np.array([0.6, 0.0, 0.8])
    oblateness = {b: {"J2": 0.01, "radius": 0.05, "axis": axis} for b in range(3)}
    p = SecularTriple.params([1.0, 0.5, 0.8], 1.0, 15.0, c=1e3, oblateness=oblateness)
    inner = (0.1, math.radians(60.0), 0.3, 0.2)
    tk = SecularTriple.zlk_timescale(p)
    r2, v2 = kepler_state(2.3, 15.0, 0.3, 0.0, 1.0, 0.0, 0.0)
    for model, y0, tend in ((SecularTriple, SecularTriple.state(inner, (0.3, 0.0, 1.0, 0.0)), 20 * tk),
                            (SinglyAveragedTriple, SinglyAveragedTriple.state(inner, r2, v2), 2 * tk)):
        system = model(relativity=True, oblate=(0, 1, 2))
        t, Y = system.integrate(y0, p, 0.0, tend, tk / 20, tolrel=1e-14, tolabs=1e-14)
        H = np.array([system.energy(y, p) for y in Y])
        L = np.array([model.angular_momentum(y, p) for y in Y])
        assert np.max(np.abs(H - H[0])) < 1e-11 * abs(H[0])
        assert np.max(np.abs((L - L[0]) @ axis)) < 1e-12 * np.linalg.norm(L[0])
        # The fixed axes exert a torque: the other components do change.
        assert np.max(np.abs(L - L[0])) > 1e-6 * np.linalg.norm(L[0])


def test_zlk_cycle_against_direct_integration():
    """Without J2 and with a J2 of the star that quenches the cycle; its equator lies in the initial inner orbit."""
    masses, a1, a2, e1_0, i0 = [1.0, 1e-3, 1.0], 1.0, 10.0, 0.05, math.radians(65.0)
    state = triple_state(masses, (a1, e1_0, i0, 0.0, 0.0, 0.0), (a2, 0.0, 0.0, 0.0, 0.0, 1.0))
    e_max = {}
    for J2 in (0.0, 0.1):
        oblateness = {0: {"J2": J2, "radius": 0.1, "i": i0, "lan": 0.0}}
        system = SecularTriple(octupole=False, oblate=oblateness)
        p = SecularTriple.params(masses, a1, a2, oblateness=oblateness)
        tk = SecularTriple.zlk_timescale(p)
        t, Y = system.integrate(SecularTriple.state((e1_0, i0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)), p,
                                0.0, 3 * tk, tk / 200, tolrel=1e-13, tolabs=1e-13)
        solver = TidesSolver(make_nbody_mincseries(3, oblate=(0,)), 18, 9, tolrel=1e-12, tolabs=1e-12)
        _, S = solver.solve(state, append_zonal_params([1.0, *masses], oblateness), 0.0, 3 * tk, tk / 200)
        secular = np.linalg.norm(Y[:, 3:6], axis=1)
        direct = np.linalg.norm(inner_eccentricity(S, masses), axis=1)
        print(f"J2 = {J2}: e_max {secular.max():.4f} secular ({system.solver.last_run_stats['accepted_steps']} steps), "
              f"{direct.max():.4f} direct ({solver.last_run_stats['accepted_steps']} steps)")
        assert abs(secular.max() - direct.max()) < 0.03
        if J2 == 0.0:
            assert abs(t[np.argmax(secular)] - t[np.argmax(direct)]) < 0.03 * tk
        e_max[J2] = secular.max()
    assert e_max[0.1] < e_max[0.0] - 0.1


def warned(system, y0, p, tend, dt):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, Y = system.integrate(y0, p, 0.0, tend, dt, tolrel=1e-12, tolabs=1e-12)
    names = {name for name in VALIDITY_LIMITS for w in caught if f"({name}:" in str(w.message)}
    assert len(names) == len(caught) and all(Path(w.filename) == Path(__file__) for w in caught)
    measures = system.validity(Y, p)
    assert names == {name for name, value in measures.items() if value > VALIDITY_LIMITS[name]}
    return names, Y


def test_validity_warnings():
    double, single = SecularTriple(octupole=False), SinglyAveragedTriple(octupole=False)
    outer = (0.0, 0.0, 0.0, 0.0)

    def run(model, masses, a2, inc, e2=0.0, tend=0.0):
        p = SecularTriple.params(masses, 1.0, a2)
        tk = SecularTriple.zlk_timescale(p)
        inner = (0.05, math.radians(inc), 0.0, 0.0)
        if model is double:
            y0 = SecularTriple.state(inner, (e2, *outer[1:]))
        else:
            y0 = SinglyAveragedTriple.state(inner, *kepler_state(sum(masses), a2, e2, 0.0, 0.0, 0.0, 0.0))
        return warned(model, y0, p, tend * tk or tk / 100, tk / 200)

    assert run(double, [1.0, 1e-3, 1.0], 16.0, 50.0, tend=3)[0] == set()
    # Near the maximum eccentricity only: the initial state is sound.
    assert run(double, [1.0, 1e-3, 1.0], 16.0, 86.0)[0] == set()
    assert run(double, [1.0, 1e-3, 1.0], 16.0, 86.0, tend=3)[0] == {"outer average"}
    assert run(single, [1.0, 1e-3, 1.0], 16.0, 86.0, tend=3)[0] == set()
    assert "inner average" in run(single, [1.0, 1e-3, 1.0], 6.0, 86.0, tend=3)[0]
    assert "hierarchy" in run(double, [1.0, 0.5, 1.0], 8.0, 0.0, e2=0.6)[0]
    # Sun-Earth-Moon: a massive perturber, stable at a quarter of the Hill radius.
    earth_moon = [3.0e-6, 3.7e-8, 1.0]
    assert "hierarchy" not in run(double, earth_moon, 389.0, 5.0)[0]
    assert "hierarchy" in run(double, earth_moon, 200.0, 5.0)[0]


def test_double_average_is_wrong_where_it_warns():
    """Smallest |j1| of a deep ZLK cycle (eps/|j1| = 0.12): only the singly averaged model reproduces it."""
    masses = [1.0, 1e-3, 1.0]
    a2, inner = 16.0, (0.05, math.radians(86.0), 0.0, 0.0)
    p = SecularTriple.params(masses, 1.0, a2)
    tk = SecularTriple.zlk_timescale(p)
    outer = (a2, 0.0, 0.0, 0.0, 0.0, 1.0)
    state = triple_state(masses, (1.0, *inner, 0.0), outer)
    solver = TidesSolver(make_nbody_mincseries(3), 18, 4, tolrel=1e-12, tolabs=1e-12)
    _, S = solver.solve(state, np.array([1.0, *masses]), 0.0, 4 * tk, tk / 3000)
    h = np.cross(S[:, 6:9] - S[:, 0:3], S[:, 9:12] - S[:, 3:6])
    direct = np.linalg.norm(h, axis=1).min() / math.sqrt(masses[0] + masses[1])
    errors = {}
    for model, y0 in ((SecularTriple, SecularTriple.state(inner, (0.0, 0.0, 0.0, 0.0))),
                      (SinglyAveragedTriple, SinglyAveragedTriple.state(inner, *kepler_state(sum(masses), *outer)))):
        names, Y = warned(model(octupole=False), y0, p, 4 * tk, tk / 3000)
        errors[bool(names)] = abs(np.linalg.norm(Y[:, 0:3], axis=1).min() / direct - 1.0)
    print(f"relative error of the smallest |j1|: doubly averaged {errors[True]:.3f}, singly {errors[False]:.3f}")
    assert errors[False] < 0.05 and errors[True] > 0.15


def test_unbound_outer_orbit_and_oblate_radius():
    oblateness = {0: {"J2": 1e-4, "radius": 0.5}}
    p = SecularTriple.params([1.0, 0.1, 0.5], 1.0, 0.0, oblateness=oblateness)
    y0 = SinglyAveragedTriple.state((0.6, 0.1, 0.0, 0.0), [30.0, 0.0, 0.0], [0.0, 0.5, 0.0])
    system = SinglyAveragedTriple(oblate=(0,))
    names, _ = warned(system, y0, p, 1.0, 1.0)
    assert names == {"oblate radius"} and "hierarchy" not in system.validity(y0, p)


def test_invalid_input_raises():
    y0 = SecularTriple.state((0.1, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
    p = SecularTriple.params([1.0, 0.1, 0.5], 1.0, 20.0)
    with pytest.raises(ValueError, match="parameters"):
        SecularTriple(oblate=(0,)).integrate(y0, p, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="speed of light"):
        SecularTriple(relativity=True).integrate(y0, p, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="oblate"):
        SecularTriple(oblate=(3,))
