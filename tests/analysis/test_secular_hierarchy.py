"""
tests/analysis/test_secular_hierarchy.py

Averaged hierarchies of any number of bodies (SecularHierarchy in
exotides/analysis/secular.py; the triple is tested in test_secular.py):

1. The averaged Hamiltonian of the triple, chains (1+3, 4+1), 2+2 and mixed trees
   against numerical quadrature over all the mean anomalies of the Legendre
   terms of the sum over pairs of bodies, at quadrupole and octupole order,
   and the size of the term that couples three nested orbits.
2. Energy, total angular momentum and the constraints conserved.
3. The averaged J2 and 1PN terms of every orbit.
4. A chain (3+1) and a 2+2 quadruple against the direct integration.
5. Every template of the catalogue: osculating orbits equal to the elements
   given, and a short integration.
6. The particular case of a triple, the validity measures and invalid input.
7. What the two terms leave out of the exact interaction, averaged, is of
   the next order.
"""

import itertools
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from exotides import HierarchicalSystemTemplates as Templates
from exotides.analysis.secular import SecularHierarchy, SecularTriple, _nested, _Orbit, secular_hamiltonian
from exotides.core import TidesSolver, vector_error_groups
from exotides.jacobi import JacobiTransform, make_jacobi_mincseries
from exotides.zonal import zonal_potential_energy

# tests/ on sys.path for the shared helpers package, also when this file runs as a script.
_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from helpers import orbit_samples  # noqa: E402

TREES = {
    "2+1": ((0, 1), 2),
    "1+2": (0, (1, 2)),
    "3+1": (((0, 1), 2), 3),
    "1+3": (0, (1, (2, 3))),
    "2+2": ((0, 1), (2, 3)),
    "4+1": ((((0, 1), 2), 3), 4),
    "3+2": (((0, 1), 2), (3, 4)),
}
MASSES = [1.0, 0.4, 0.7, 0.25, 0.6]


def sides_mass(orbit, masses):
    return [sum(masses[b] for b in side) for side in orbit]


def averaged_legendre(orbits, masses, axes, elements, G):
    """Quadrupole and octupole terms of the interactions, averaged by quadrature over every orbit."""
    n = len(masses)
    totals = np.zeros(2)
    lever = np.asarray(JacobiTransform(masses, orbits).Ainv)[:, 1:]      # x_b from the Jacobi vectors
    for K, (inner, outer) in enumerate(orbits):
        inside = [k for k in range(n - 1) if k != K and set(sum(orbits[k], ())) <= set(inner + outer)]
        # The orbits inside enter as polynomials of degree 3 in cos E, sin E, times the weight.
        samples = {k: orbit_samples(axes[k], *elements[k], 5) for k in inside}
        R, W = orbit_samples(axes[K], *elements[K], 128)
        R_norm = np.linalg.norm(R, axis=1)
        for choice in itertools.product(range(5), repeat=len(inside)):
            w = {k: samples[k][0][c] for k, c in zip(inside, choice)}
            weight = math.prod(samples[k][1][c] for k, c in zip(inside, choice))
            x = [sum((lever[b, k] * w[k] for k in inside), np.zeros(3)) for b in range(n)]
            for i, j in itertools.product(inner, outer):
                s = x[j] - x[i]
                s_norm = np.linalg.norm(s)
                if s_norm == 0.0:
                    continue
                cos = -(R @ s) / (R_norm * s_norm)
                scale = -G * masses[i] * masses[j] * weight
                totals[0] += scale * np.sum(W * s_norm ** 2 / R_norm ** 3 * 0.5 * (3 * cos ** 2 - 1))
                totals[1] += scale * np.sum(W * s_norm ** 3 / R_norm ** 4 * 0.5 * (5 * cos ** 3 - 3 * cos))
    return totals


def random_elements(rng, n):
    return [(rng.uniform(0.1, 0.5), rng.uniform(0, np.pi), *rng.uniform(0, 2 * np.pi, 2)) for _ in range(n)]


@pytest.mark.parametrize("name", ["2+1", "1+3", "2+2", "4+1", "3+2"])
def test_hamiltonian_matches_quadrature(name):
    rng = np.random.default_rng(3)
    orbits = SecularHierarchy(TREES[name], use_numba=False).orbits
    n = len(orbits) + 1
    masses, G = MASSES[:n], 1.3
    # Little separation, so that no term is negligible.
    axes = [3.0 ** len(inner + outer) for inner, outer in orbits]
    elements = random_elements(rng, n - 1)
    quad, octu = averaged_legendre(orbits, masses, axes, elements, G)
    y, p = SecularHierarchy.state(*elements), SecularHierarchy.params(masses, axes, G=G)
    h_quad = secular_hamiltonian(y, p, octupole=False, orbits=orbits)
    h_oct = secular_hamiltonian(y, p, orbits=orbits) - h_quad
    assert abs(h_quad - quad) < 1e-12 * abs(quad)
    assert abs(h_oct - octu) < 1e-10 * abs(octu)


def test_three_orbit_term():
    """With pairs of equal masses in l and k only the coupling of three nested orbits is left at octupole order."""
    orbits = SecularHierarchy(TREES["3+1"], use_numba=False).orbits
    masses, axes = [0.5, 0.5, 1.0, 0.8], [1.0, 6.0, 40.0]
    elements = random_elements(np.random.default_rng(8), 3)
    y, p = SecularHierarchy.state(*elements), SecularHierarchy.params(masses, axes)
    h_oct = secular_hamiltonian(y, p, orbits=orbits) - secular_hamiltonian(y, p, octupole=False, orbits=orbits)
    # The octupole of (0, 1) with body 2 or 3 vanishes, and so does that of the middle orbit with body 3.
    _, expected = averaged_legendre(orbits, masses, axes, elements, 1.0)
    assert abs(expected) > 1e-10 and abs(h_oct - expected) < 1e-10 * abs(expected)


@pytest.mark.parametrize("name", ["1+2", "3+2"])
def test_conservation(name):
    model = SecularHierarchy(TREES[name], relativity=True)
    n = model.n_bodies
    axes = [10.0 ** (len(inner + outer) - 2) for inner, outer in model.orbits]
    p = SecularHierarchy.params(MASSES[:n], axes, c=300.0)
    y0 = SecularHierarchy.state(*random_elements(np.random.default_rng(4), n - 1))
    # Ten times the fastest of the couplings.
    tend = 10 * min(model.zlk_timescale(p, k, K) for k, K, _ in _nested([_Orbit(o, MASSES, 0.0) for o in model.orbits]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, Y = model.integrate(y0, p, 0.0, tend, tend / 20, tolrel=1e-14, tolabs=1e-14)
    H = np.array([model.energy(y, p) for y in Y])
    L = np.array([model.angular_momentum(y, p) for y in Y])
    vectors = Y.reshape(len(Y), -1, 2, 3)
    print(f"{name}: {model.solver.last_run_stats['accepted_steps']} steps, dH/H {np.max(np.abs(H / H[0] - 1)):.1e}")
    assert np.max(np.abs(Y - Y[0])) > 0.05
    assert np.max(np.abs(H - H[0])) < 1e-11 * abs(H[0])
    assert np.max(np.abs(L - L[0])) < 1e-12 * np.linalg.norm(L[0])
    assert np.max(np.abs(np.sum(vectors ** 2, axis=(2, 3)) - 1.0)) < 1e-12
    assert np.max(np.abs(np.sum(vectors[:, :, 0] * vectors[:, :, 1], axis=2))) < 1e-12


def test_oblate_and_relativistic_terms():
    model = SecularHierarchy(TREES["1+3"], use_numba=False)
    masses, axes, G, c = MASSES[:4], [1.0, 9.0, 80.0], 1.3, 50.0
    oblateness = {0: {"J2": 1e-3, "radius": 0.2, "axis": [0.1, 0.4, 0.8]},
                  2: {"J2": 4e-3, "radius": 0.1, "axis": [0.5, -0.3, 0.2]}}
    elements = random_elements(np.random.default_rng(6), 3)
    y = SecularHierarchy.state(*elements)
    p = SecularHierarchy.params(masses, axes, G=G, c=c, oblateness=oblateness)
    plain = secular_hamiltonian(y, p, orbits=model.orbits)

    expected = 0.0
    for k, orbit in enumerate(model.orbits):
        r, w = orbit_samples(axes[k], *elements[k], 512)
        states = np.zeros((len(r), 12))
        states[:, 6:9] = r
        for body, spec in oblateness.items():
            for side in (0, 1):
                if body in orbit[side]:
                    pair = [masses[body], sides_mass(orbit, masses)[1 - side]]
                    expected += np.sum(w * zonal_potential_energy(states, pair, G, {0: spec}))
    term = secular_hamiltonian(y, p, oblate=(0, 2), orbits=model.orbits) - plain
    assert abs(term - expected) < 1e-11 * abs(expected)

    expected = 0.0
    for a, (e, *_), orbit in zip(axes, elements, model.orbits):
        m_in, m_out = sides_mass(orbit, masses)
        expected -= 3 * (G * (m_in + m_out)) ** 2 * m_in * m_out / (m_in + m_out) / (c * a) ** 2 / math.sqrt(1 - e * e)
    term = secular_hamiltonian(y, p, relativity=True, orbits=model.orbits) - plain
    assert abs(term - expected) < 1e-11 * abs(expected)


def direct_state(model, masses, axes, elements, anomalies):
    """Barycentric N-body state from the elements of every orbit."""
    from exotides.orbital import keplerian_to_cartesian
    w = [np.zeros(6)]
    for orbit, a, (e, i, omega, Omega), f in zip(model.orbits, axes, elements, anomalies):
        r, v = keplerian_to_cartesian(a, e, i, Omega, omega, f, sum(sides_mass(orbit, masses)))
        w.append(np.concatenate([r, v]))
    return JacobiTransform(masses, model.orbits).to_barycentric(np.concatenate(w))


@pytest.mark.parametrize("name, masses, axes, inclinations, tend", [
    ("3+1", [1.0, 0.3, 0.5, 0.6], [1.0, 12.0, 110.0], (60.0, 0.0, 65.0), 2.0e4),
    ("2+2", [1.0, 0.3, 0.8, 0.5], [1.0, 1.3, 20.0], (65.0, 50.0, 0.0), 2.0e4),
])
def test_against_direct_integration(name, masses, axes, inclinations, tend):
    model = SecularHierarchy(TREES[name])
    elements = [(e, math.radians(i), 0.4, Omega) for e, i, Omega in zip((0.1, 0.15, 0.2), inclinations, (0.0, 1.0, 0.3))]
    state = direct_state(model, masses, axes, elements, (0.5, 2.0, 1.2))
    model, y0, p = SecularHierarchy.from_state(state, masses, TREES[name])
    assert np.max(np.abs(y0 - SecularHierarchy.state(*elements))) < 1e-12

    dt = tend / 2000
    t, Y = model.integrate(y0, p, 0.0, tend, dt, tolrel=1e-12, tolabs=1e-12)
    transform = JacobiTransform(masses, model.orbits)
    n = len(masses)
    solver = TidesSolver(make_jacobi_mincseries(transform), 6 * n, n + 1, tolrel=1e-11, tolabs=1e-11,
                         error_groups=vector_error_groups(6 * n, size=3, skip=(0, 1)))
    _, W = solver.solve(transform.to_jacobi(state), np.array([1.0, *masses]), 0.0, tend, dt)
    D, _ = model.osculating(transform.to_barycentric(W), masses)
    change = np.max(np.abs(Y - Y[0]), axis=0).reshape(-1, 6).max(axis=1)
    error = np.sqrt(np.mean((Y - D) ** 2, axis=0)).reshape(-1, 6).max(axis=1)
    print(f"{name}: change of the vectors of each orbit {np.round(change, 3)}, rms difference {np.round(error, 3)}; "
          f"{model.solver.last_run_stats['accepted_steps']} steps against {solver.last_run_stats['accepted_steps']}")
    assert np.all(change[:2] > 0.2) and np.all(error < 0.02)


def test_every_template():
    for template in Templates.all():
        key, n = template.key, template.n_bodies
        if n < 2:
            continue
        masses = [{"star": 1.0, "planet": 1e-4, "moon": 1e-7}[kind] for kind in template.body_types]
        elements = Templates.default_elements(key, masses=masses, eccentricity=0.05)
        model, y0, p = SecularHierarchy.from_template(key, masses, elements, c=1e4, use_numba=False)
        assert model.n_bodies == n and list(p[1:n + 1]) == masses, key
        # Every orbit has the elements given for one of the bodies.
        given = sorted((elements[b]["a"], elements[b]["e"], elements[b]["i"]) for b in range(1, n))
        found = sorted((a, e, i) for a, (e, i, *_) in zip(p[n + 1:2 * n], model.elements(y0)))
        assert np.max(np.abs(np.array(given) - np.array(found))) < 1e-9, key
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, Y = model.integrate(y0, p, 0.0, 1.0, 1.0)
        H = [model.energy(y, p) for y in Y]
        assert abs(H[-1] - H[0]) < 1e-12 * abs(H[0]), key


def test_template_with_oblate_body_and_default_elements():
    masses = [1.0, 1e-3, 1e-6]
    oblateness = {1: {"J2": 1e-2, "radius": 1e-3}}
    model, y0, p = SecularHierarchy.from_template("star_planet_moon", masses, oblateness=oblateness, octupole=False)
    assert model.oblate == (1,) and not model.relativity and not model.octupole
    model.integrate(y0, p, 0.0, 100.0, 10.0)
    # A template not listed in the order of its tree, where the moon (3) comes before the outer planet (2).
    masses = [1.0, 1e-3, 2e-3, 1e-6]
    model, _, p = SecularHierarchy.from_template("star_two_planets_inner_moon", masses, use_numba=False,
                                                 oblateness={2: {"J2": 1e-2, "radius": 1e-3}})
    assert model.oblate == (2,) and list(p[1:5]) == masses
    assert model.orbits == (((1,), (3,)), ((0,), (1, 3)), ((0, 1, 3), (2,)))


def test_triple_is_a_particular_case():
    inner, outer = (0.1, 1.2, 0.3, 0.2), (0.5, 0.0, 1.0, 0.0)
    p = SecularTriple.params(MASSES[:3], 1.0, 15.0, c=1e3)
    assert np.array_equal(p, SecularHierarchy.params(MASSES[:3], [1.0, 15.0], c=1e3))
    y0 = SecularTriple.state(inner, outer)
    triple, general = SecularTriple(relativity=True), SecularHierarchy(((0, 1), 2), relativity=True)
    tk = SecularTriple.zlk_timescale(p)
    assert abs(general.zlk_timescale(p) / tk - 1.0) < 1e-14
    assert np.array_equal(triple.integrate(y0, p, 0.0, tk, tk)[1], general.integrate(y0, p, 0.0, tk, tk)[1])
    assert np.allclose(triple.angular_momentum(y0, p), general.angular_momentum(y0, p), rtol=1e-15)
    # Naming the bodies of the outer side first reverses the outer vector: the same system.
    swapped = SecularHierarchy((0, (1, 2)))
    q = SecularHierarchy.params([MASSES[2], *MASSES[:2]], [1.0, 15.0])
    y_swapped = np.concatenate([y0[:9], -y0[9:]])
    assert abs(swapped.energy(y_swapped, q) / SecularTriple().energy(y0, p) - 1.0) < 1e-13


def test_validity_names_the_orbits():
    model = SecularHierarchy(TREES["3+1"])
    elements = [(0.1, 0.0, 0.0, 0.0)] * 3
    sound = SecularHierarchy.params([1.0, 0.5, 0.5, 0.5], [1.0, 20.0, 400.0])
    tight = SecularHierarchy.params([1.0, 0.5, 0.5, 0.01], [1.0, 20.0, 50.0])
    y0 = SecularHierarchy.state(*elements)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.integrate(y0, sound, 0.0, 1.0, 1.0)
    with pytest.warns(RuntimeWarning, match=r"hierarchy: .*\(\(0, 1\), \(2,\)\) inside \(\(0, 1, 2\), \(3,\)\)"):
        model.integrate(y0, tight, 0.0, 1.0, 1.0)


def test_hierarchies_given_as_trees_or_orbits():
    for tree in (*TREES.values(), (0, 1), (((0, 1), (2, 3)), ((4, 5), (6, 7)))):
        orbits = SecularHierarchy(tree, use_numba=False, octupole=False).orbits
        assert SecularHierarchy(orbits, use_numba=False, octupole=False).orbits == orbits
        assert len(orbits[0][0]) == len(orbits[0][1]) == 1


def test_invalid_input_raises():
    with pytest.raises(ValueError, match="innermost first"):
        SecularHierarchy((((0,), (1,)), ((0,), (2,))))
    with pytest.raises(ValueError, match="semi-major axes"):
        SecularHierarchy.params([1.0, 1.0, 1.0], [1.0])
    model = SecularHierarchy(TREES["2+2"], use_numba=False)
    p = SecularHierarchy.params([1.0] * 4, [1.0, 1.0, 20.0])
    with pytest.raises(ValueError, match="not inside"):
        model.zlk_timescale(p, 0, 1)
    with pytest.raises(ValueError, match="bound"):
        SecularHierarchy.from_state([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 5, 0], [1.0, 0.1], (0, 1))


def test_residual_of_the_expansion():
    """The phase average of the exact interaction differs from the two terms by the next order of the expansion."""
    rng = np.random.default_rng(2)
    model = SecularHierarchy(TREES["2+2"])
    masses, elements = MASSES[:4], random_elements(rng, 3)
    residual = []
    for scale in (8.0, 16.0):
        axes = [1.0, 1.2, scale]
        p = SecularHierarchy.params(masses, axes)
        w = [orbit_samples(a, *el, 32) for a, el in zip(axes, elements)]
        potential = 0.0
        for (r0, w0), (r1, w1) in itertools.product(zip(*w[0]), zip(*w[1])):
            x = [-masses[1] / sum(masses[:2]) * r0, masses[0] / sum(masses[:2]) * r0,
                 -masses[3] / sum(masses[2:]) * r1, masses[2] / sum(masses[2:]) * r1]
            for i, j in itertools.product((0, 1), (2, 3)):
                potential -= masses[i] * masses[j] * w0 * w1 * np.sum(w[2][1] / np.linalg.norm(w[2][0] + x[j] - x[i], axis=1))
        two_points = -math.prod(sides_mass(model.orbits[2], masses)) / scale
        residual.append(abs(potential - two_points - model.energy(SecularHierarchy.state(*elements), p)))
    # Hexadecapole order: the residual falls as scale^-5.
    assert 2.0 ** 4.5 < residual[0] / residual[1] < 2.0 ** 5.5
