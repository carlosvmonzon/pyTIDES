"""
tests/physics/test_forces.py

User-defined forces added to the N-body equations (exotides/forces.py):

1. A linear drag on a planet relative to its star shrinks a circular orbit
   as a(t) = a0 exp(-2 gamma t), through the template API.
2. A conservative force from a user potential (a harmonic background field)
   conserves the total energy including that potential.
3. The force's parameters are read from the parameter vector: changing them
   changes the dynamics with the same generator (no new trace).
4. Combined with oblateness and EIH, the generated accelerations are the sum
   of the separate parts.
5. Arbitrary precision gives the same coefficients as double precision, and
   the compiled and pure-Python replays agree.
6. Invalid forces raise.
7. In the template API the bodies are those of the template, in every
   precision and coordinates.
"""

import numpy as np
import pytest

from exotides.core import HAS_GMPY2, TidesSolver, gmpy2
from exotides.forces import Force, append_force_params, linear_drag, make_nbody_mincseries
from exotides.hierarchy import HierarchicalSystemTemplates
from exotides.zonal import append_zonal_params
from exotides.nbody import compute_energy
from exotides.orbital import cartesian_to_keplerian
from exotides.relativity import append_pn_params

CIRCULAR = {1: {"a": 1.0, "e": 0.0, "i": 0.0, "lan": 0.0, "aop": 0.0, "ta": 0.0}}


def harmonic(t, pos, vel, mu, q):
    """a_i = -k x_i: potential energy sum_i m_i k |x_i|^2 / 2."""
    return [[-q[0] * pos[i][c] for c in range(3)] for i in range(len(pos))]


def accelerations(generator, v, p):
    n = len(v) // 6
    XVAR = np.zeros((3, 6 * n + 1))
    generator(0.0, v, p, XVAR, 1, 2)
    return np.array([XVAR[1, 6 * i + 4:6 * i + 7] for i in range(n)])


def test_linear_drag_semi_major_axis_decay():
    gamma = 2e-4
    masses = [1.0, 1e-6]
    tend = 300.0
    t_hist, states, p_init, _ = HierarchicalSystemTemplates.solve_nbody(
        "star_planet", masses, elements=CIRCULAR, tend=tend, dt=tend / 6,
        forces=[linear_drag(1, 0, gamma)], tolrel=1e-13, tolabs=1e-13)
    assert len(p_init) == 1 + 2 + 1 and p_init[-1] == gamma
    mu = sum(masses)
    a = [cartesian_to_keplerian(s[6:9] - s[0:3], s[9:12] - s[3:6], mu)["a"] for s in states]
    expected = np.exp(-2.0 * gamma * t_hist)
    worst = np.max(np.abs(np.array(a) / expected - 1.0))
    print(f"a(t)/a0 exp(-2 gamma t) - 1: worst {worst:.2e} (a shrinks to {a[-1]:.4f})")
    # Corrections of relative order (gamma/n)^2 and the tiny reaction-free
    # momentum loss of the star.
    assert worst < 1e-4


def test_conservative_user_force_conserves_energy():
    masses = [1.0, 1e-3, 1e-5]
    k = 1e-3
    force = Force(harmonic, params=[k], name="harmonic")
    t_hist, states, p_init, _ = HierarchicalSystemTemplates.solve_nbody(
        "star_planet_moon", masses, tend=50.0, dt=5.0, forces=[force], tolrel=1e-14, tolabs=1e-14)
    potential = np.array([sum(m * k * np.dot(s[6 * i:6 * i + 3], s[6 * i:6 * i + 3]) / 2.0
                              for i, m in enumerate(masses)) for s in states])
    energy = compute_energy(states, masses, 1.0) + potential
    drift = np.max(np.abs(energy / energy[0] - 1.0))
    print(f"energy with the harmonic field: max relative drift {drift:.2e}")
    assert drift < 1e-12
    # The field is not negligible: without it the energy would differ.
    assert np.max(np.abs(potential)) > 1e3 * drift * abs(energy[0])


def test_parameters_are_read_from_p():
    v, p, _ = HierarchicalSystemTemplates.initial_conditions("star_planet", [1.0, 1e-3], elements=CIRCULAR)
    force = linear_drag(1, 0, 0.0)
    generator = make_nbody_mincseries(2, forces=[force])
    base = accelerations(generator, v, append_force_params(p, [force]))
    dragged = accelerations(generator, v, np.append(p, 0.5))
    rel_v = v[9:12] - v[3:6]
    assert np.allclose(dragged[1] - base[1], -0.5 * rel_v, rtol=1e-12, atol=1e-15)
    assert np.array_equal(dragged[0], base[0])


def test_combination_is_the_sum_of_its_parts():
    key, masses = "star_planet_moon", [1.0, 1e-3, 1e-5]
    v, p, _ = HierarchicalSystemTemplates.initial_conditions(key, masses)
    oblateness = {1: {"J2": 1e-2, "radius": 1e-3, "i": 0.3, "lan": 0.1}}
    force = Force(harmonic, params=[1e-3])
    p_c = append_pn_params(p, 1e3)
    full = accelerations(make_nbody_mincseries(3, relativity="eih", oblate=[1], forces=[force]),
                         v, append_force_params(append_zonal_params(p_c, oblateness, n_bodies=3), [force]))
    eih_j2 = accelerations(make_nbody_mincseries(3, relativity="eih", oblate=[1]),
                           v, append_zonal_params(p_c, oblateness, n_bodies=3))
    expected_force = np.array([[-1e-3 * x for x in v[6 * i:6 * i + 3]] for i in range(3)])
    assert np.allclose(full - eih_j2, expected_force, rtol=1e-9, atol=1e-18)


@pytest.mark.skipif(not HAS_GMPY2, reason="gmpy2 not installed")
def test_arbitrary_precision_and_compiled_replay():
    v, p, _ = HierarchicalSystemTemplates.initial_conditions("star_planet_moon", [1.0, 1e-3, 1e-5])
    force = Force(harmonic, params=[1e-3])
    p = append_force_params(p, [force])
    order = 10
    compiled = np.zeros((order + 1, 19))
    python = np.zeros((order + 1, 19))
    make_nbody_mincseries(3, forces=[force], use_numba=True)(0.0, v, p, compiled, order, order)
    make_nbody_mincseries(3, forces=[force], use_numba=False)(0.0, v, p, python, order, order)
    assert np.max(np.abs(compiled - python)) <= 1e-15 * np.max(np.abs(python))

    gmpy2.get_context().precision = 128
    v_mp = [gmpy2.mpfr(float(x)) for x in v]
    p_mp = [gmpy2.mpfr(float(x)) for x in p]
    mp = np.empty((order + 1, 19), dtype=object)
    mp.fill(gmpy2.mpfr(0))
    make_nbody_mincseries(3, forces=[force])(0.0, v_mp, p_mp, mp, order, order)
    difference = np.max(np.abs(mp.astype(np.float64) - python)) / np.max(np.abs(python))
    assert difference < 1e-13


def test_invalid_forces_raise():
    v, p, _ = HierarchicalSystemTemplates.initial_conditions("star_planet", [1.0, 1e-3])
    with pytest.raises(TypeError):
        make_nbody_mincseries(2, forces=[harmonic])
    with pytest.raises(TypeError):
        Force("not callable")
    bad = Force(lambda t, pos, vel, mu, q: [[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="accelerations"):
        make_nbody_mincseries(2, forces=[bad])
    # Also in Jacobi coordinates (one orbit: body 1 around body 0).
    with pytest.raises(ValueError, match="accelerations"):
        make_nbody_mincseries(2, forces=[bad], orbits=[((0,), (1,))])


def towards_star(t, pos, vel, mu, q):
    """Uses the three lists: drag and attraction of body 2 (the outer planet) by body 0."""
    acc = [[0.0, 0.0, 0.0] for _ in pos]
    acc[2] = [q[0] * mu[0] * (pos[0][c] - pos[2][c]) - q[1] * vel[2][c] for c in range(3)]
    acc[0] = [-q[0] * mu[2] * (pos[0][c] - pos[2][c]) for c in range(3)]
    return acc


@pytest.mark.parametrize("options", [{}, {"coordinates": "jacobi"}, {"physics": "eih", "speed_of_light": 1e3},
                                     pytest.param({"precision": "dd"}, marks=pytest.mark.skipif(
                                         not HAS_GMPY2, reason="requires gmpy2"))])
def test_forces_see_the_bodies_of_the_template(options):
    """A template whose moon (3) orbits the inner planet (1): the tree visits it before the outer planet (2)."""
    key, masses = "star_two_planets_inner_moon", [1.0, 1e-3, 2e-3, 1e-6]
    forces = [Force(towards_star, [0.1, 0.05]), linear_drag(2, 0, 0.02)]
    _, states, p, _ = HierarchicalSystemTemplates.solve_nbody(
        key, masses, forces=forces, tend=1.0, dt=0.5, tolrel=1e-14, tolabs=1e-14, **options)
    v0, p0, _ = HierarchicalSystemTemplates.initial_conditions(key, masses)
    c = options.get("speed_of_light")
    if c:
        p0 = append_pn_params(p0, c)
    p0 = append_force_params(p0, forces)
    assert np.array_equal(p.astype(float), p0) and list(p0[1:5]) == masses
    series = make_nbody_mincseries(4, relativity="eih" if c else None, forces=forces)
    _, expected = TidesSolver(series, 24, len(p0), tolrel=1e-14, tolabs=1e-14).solve(v0, p0, 0.0, 1.0, 0.5)
    assert np.max(np.abs(states.astype(float) - expected)) < 1e-11


if __name__ == "__main__":
    test_linear_drag_semi_major_axis_decay()
    test_conservative_user_force_conserves_energy()
    test_parameters_are_read_from_p()
    test_combination_is_the_sum_of_its_parts()
