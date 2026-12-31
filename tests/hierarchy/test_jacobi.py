"""
tests/hierarchy/test_jacobi.py

Hierarchical Jacobi coordinates (exotides/jacobi.py):

- the transformation: exact round trip, the forward and inverse matrices
  are inverse to each other, the pair-separation coefficients are exactly
  +-1/0 where they should be, the tree read from a ``HierarchicalSystem``
  matches the template's structure, and the kinetic energy is diagonal;
- the series generator: its Taylor coefficients equal the barycentric ones
  transformed to Jacobi coordinates (Numba core and traced generator, double
  and 128-bit precision), its two Numba cores (few and many pairs) give the
  same ones bit by bit, and it refuses masses other than the transform's;
- the traced generator for the other physics (1PN "pn" and "eih", J2,
  user forces, and all of them together; exotides.forces.jacobi_nbody_rhs):
  the same check of the Taylor coefficients, in double and 128-bit
  precision;
- the template API (``coordinates="jacobi"``): same trajectories as the
  barycentric integration with every physics, barycentric output,
  arbitrary precision;
- the reason for all this: in a triple whose inner binary is ~800 times
  faster than the outer orbit, at a round-off-dominated tolerance, the
  energy is conserved much better than in barycentric coordinates, with
  Newtonian gravity and with an oblate body.
"""

import math

import numpy as np
import pytest

from exotides import _fast_nbody
from exotides.core import HAS_GMPY2, TidesSolver, gmpy2
from exotides.forces import append_force_params, linear_drag, make_nbody_mincseries
from exotides.hierarchy import HierarchicalSystemTemplates
from exotides.zonal import append_zonal_params, zonal_potential_energy
from exotides.jacobi import JacobiTransform, make_jacobi_mincseries, orbits_from_tree
from exotides.nbody import _nbody_mincseries_core, compute_energy, nbody_mincseries
from exotides.orbital import HierarchicalSystem
from exotides.relativity import append_pn_params


def tight_triple(a_in=0.01):
    """Inner binary (1, 0.5) at a_in, third star 0.8 at a = 1, inclined."""
    system = HierarchicalSystem(G=1.0)
    system.add_body("A", mass=1.0)
    system.add_body("B", mass=0.5, parent_name="A",
                    elements={"a": a_in, "e": 0.3, "i": 0.0, "lan": 0.0, "aop": 0.0, "ta": 0.0})
    system.add_body("C", mass=0.8, parent_name="A",
                    elements={"a": 1.0, "e": 0.2, "i": 0.6, "lan": 0.3, "aop": 0.5, "ta": 1.0})
    v_init, p_init, nodes = system.generate()
    return system, v_init, p_init, nodes


# ---------------------------------------------------------------------------
# Transformation
# ---------------------------------------------------------------------------

def test_transform_quadruple():
    masses = [1.0, 0.7, 0.9, 0.4]
    tr = JacobiTransform.from_tree(masses, ((0, 1), (2, 3)))
    assert tr.orbits == (((0,), (1,)), ((2,), (3,)), ((0, 1), (2, 3)))
    assert np.allclose(tr.A @ tr.Ainv, np.eye(4), atol=1e-15)
    # Pairs inside each binary are separated by exactly their own vector.
    assert list(tr.D[tr.pairs.index((0, 1))]) == [0.0, 1.0, 0.0, 0.0]
    assert list(tr.D[tr.pairs.index((2, 3))]) == [0.0, 0.0, 1.0, 0.0]
    # A cross pair has exactly 1 on the outer orbit.
    assert tr.D[tr.pairs.index((0, 2)), 3] == 1.0

    rng = np.random.default_rng(1)
    state = rng.normal(size=24)
    assert np.max(np.abs(tr.to_barycentric(tr.to_jacobi(state)) - state)) < 1e-15

    # Kinetic energy is diagonal in hierarchical Jacobi coordinates.
    vel = state.reshape(4, 6)[:, 3:]
    kinetic = 0.5 * sum(m * v @ v for m, v in zip(masses, vel))
    w = tr.to_jacobi(state).reshape(4, 6)[:, 3:]
    kinetic_j = 0.5 * sum(mu * v @ v for mu, v in zip(tr.reduced_masses(), w))
    assert abs(kinetic_j / kinetic - 1.0) < 1e-14


def test_invalid_trees():
    for tree in (((0, 1), 1), (0, 1, 2), (0, 1.0), (0, None), (0, (1,)), 5, "01"):
        with pytest.raises(ValueError):
            orbits_from_tree(tree)
    with pytest.raises(ValueError):
        JacobiTransform.from_tree([1.0, 1.0], ((0, 1), 2))
    for orbits in (
        [((0,), (1,)), ((0,), (2,))],               # no orbit contains the three bodies
        [((0,), (1,)), ((0,), (1,))],               # one orbit twice
        [((0,), (1,)), ((0, 1), (2, 3))],           # a body that does not exist
        [((0,), (1,)), ((0, 2), (1,))],             # (0, 2) is not split
        [((0,), (1,)), ((0, 1), (1, 2))],           # body 1 on both sides
        [((0, 1), ()), ((0, 1), (2,))],             # an empty side
        [((0, 1), (2,))],                           # an orbit missing
    ):
        for build in (lambda: JacobiTransform([1.0, 0.5, 0.8], orbits), lambda: make_nbody_mincseries(3, orbits=orbits)):
            with pytest.raises(ValueError, match="binary tree|need 2 orbits"):
                build()
    with pytest.raises(ValueError):
        HierarchicalSystemTemplates.solve_nbody("star_planet", [1.0, 1e-3], coordinates="polar")


def test_orbits_in_any_order():
    masses, orbits = [1.0, 0.5, 0.8], [((0, 1), (2,)), ((0,), (1,))]
    tr = JacobiTransform(masses, orbits)
    ref = JacobiTransform(masses, orbits[::-1])
    assert np.array_equal(tr.A, ref.A[[0, 2, 1]]) and np.array_equal(tr.Ainv, ref.Ainv[:, [0, 2, 1]])


@pytest.mark.skipif(not HAS_GMPY2, reason="gmpy2 not installed")
def test_energy_in_mpfr():
    system, v, p, nodes = tight_triple()
    with gmpy2.context(gmpy2.get_context(), precision=200):
        masses = [gmpy2.mpfr(str(m)) for m in p[1:]]
        tr = JacobiTransform.from_system(system, nodes)
        high = JacobiTransform(masses, tr.orbits)
        w = tr.to_jacobi(v)
        # mpfr masses with a float64 state, one or several.
        assert abs(high.energy(w, 1.0) / tr.energy(w, 1.0) - 1) < 1e-14
        assert high.energy(np.array([w, w]), 1.0)[1] == high.energy(w, 1.0)
        # G is read as the decimal it prints as, as in the integration.
        wm = high.to_jacobi(np.array([gmpy2.mpfr(str(x)) for x in v], dtype=object))
        exact = gmpy2.mpfr("0.1")
        assert high.energy(wm, 0.1) == high.energy(wm, exact) == tr.energy(wm, 0.1)
        assert np.array_equal(high.acceleration_matrix(0.1), high.acceleration_matrix(exact))
        kinetic = high.energy(wm, 0)
        assert abs((high.energy(wm, 0.1) - kinetic) * 10 / (high.energy(wm, 1) - kinetic) - 1) < 1e-50


@pytest.mark.skipif(not HAS_GMPY2, reason="gmpy2 not installed")
@pytest.mark.parametrize("mpfr_masses", [False, True])
def test_mpfr_states_keep_their_precision(mpfr_masses):
    # The gmpy2 context of the caller (53 bits by default) does not matter.
    system, v, p, nodes = tight_triple()
    orbits = JacobiTransform.from_system(system, nodes).orbits

    def compute():
        masses = [gmpy2.mpfr(str(m)) for m in (1.0, 0.5, 0.8)] if mpfr_masses else [1.0, 0.5, 0.8]
        tr = JacobiTransform(masses, orbits)
        w = tr.to_jacobi(state)
        return [*w, *tr.to_barycentric(w), tr.energy(w, 0.1), compute_energy(state, masses, 0.1)]

    with gmpy2.context(gmpy2.get_context(), precision=150):
        state = np.array([gmpy2.mpfr(str(x)) / 3 for x in v], dtype=object)
        if mpfr_masses:
            # Masses given with fewer digits do not limit the coordinates.
            exact = [gmpy2.mpfr(gmpy2.mpfr(str(m), 53)) for m in (1.0, 0.5, 0.8)]
            reference = JacobiTransform(exact, orbits)
            expected = [*reference.to_jacobi(state), *state, reference.energy(reference.to_jacobi(state), 0.1),
                        compute_energy(state, exact, 0.1)]
        else:
            expected = compute()
    with gmpy2.context(gmpy2.get_context(), precision=53):
        result = compute()
        assert gmpy2.get_context().precision == 53
    assert all(x.precision == 150 for x in result)
    with gmpy2.context(gmpy2.get_context(), precision=150):
        assert max(abs(a - b) for a, b in zip(result, expected)) < 1e-42
        assert max(abs(a - b) for a, b in zip(result[18:36], state)) < 1e-42
        assert abs(result[-1] / result[-2] - 1) < 1e-40


@pytest.mark.skipif(not HAS_GMPY2, reason="gmpy2 not installed")
def test_dd_energy_without_setting_the_context():
    masses, runs = [1.0, 1e-3, 1e-5], []
    with gmpy2.context(gmpy2.get_context(), precision=53):
        for coordinates in ("barycentric", "jacobi"):
            _, states, _, _ = HierarchicalSystemTemplates.solve_nbody(
                "star_planet_moon", masses, tend=1.0, dt=0.25, precision="dd", coordinates=coordinates)
            tr = JacobiTransform.from_tree(masses, (0, (1, 2)))
            runs += [compute_energy(states, masses, 1.0), tr.energy(tr.to_jacobi(states), 1.0)]
    for energy in runs:
        with gmpy2.context(gmpy2.get_context(), precision=128):
            error = float(max(abs(energy / energy[0] - 1)))
        assert error < 1e-27, f"{error:.1e}"


def test_tree_from_template():
    key = "binary_s_planet_moon"     # A, B, planet around A, moon around the planet
    masses = [1.0, 0.8, 1e-3, 1e-5]
    elements = HierarchicalSystemTemplates.default_elements(key, masses=masses)
    system = HierarchicalSystemTemplates.build(key, masses, elements)
    _, _, nodes = system.generate()
    tr = JacobiTransform.from_system(system, nodes)
    names = [node.name for node in nodes]
    named = [(tuple(names[b] for b in inner), tuple(names[b] for b in outer)) for inner, outer in tr.orbits]
    print(named)
    # Innermost first: moon around planet, (planet+moon) around A, then B around that.
    assert named[0] == (("Planet",), ("Moon",))
    assert named[1] == (("Star A",), ("Planet", "Moon"))
    assert set(named[2][1]) == {"Star B"}


# ---------------------------------------------------------------------------
# Series generator
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("orbits", [
    [((0,), (1,))],
    [((0,), (1,)), ((0, 1), (2,))],
    [((0,), (1,)), ((2,), (3,)), ((0, 1), (2, 3))],
    [((0,), (1,)), ((2,), (3,)), ((0, 1), (2, 3)), ((0, 1, 2, 3), (4,))],
    [(tuple(range(k)), (k,)) for k in range(1, 9)],
])
def test_numba_cores_are_bit_identical(orbits):
    if not _fast_nbody.HAS_NUMBA:
        pytest.skip("numba is not installed")
    n = len(orbits) + 1
    max_order = 24
    for separation in (1.0, 1e-5, 0.0):
        rng = np.random.default_rng(n)
        masses = 10.0 ** rng.uniform(-6, 1, n)
        v = rng.normal(size=6 * n)
        v[6:9] = v[:3] + separation * rng.normal(size=3)
        tr = JacobiTransform(masses, orbits)
        w = tr.to_jacobi(v)
        if separation == 0.0:
            w[6:9] = 0.0  # an exact collision of the first pair
        p = np.concatenate(([39.5], masses))
        scalar, vectorized = np.zeros((2, max_order + 1, 6 * n + 1))
        for order in (20, 9):  # the second call finds the work arrays used
            make_jacobi_mincseries(tr, use_numba="scalar")(0.3, w, p, scalar, order, max_order)
            make_jacobi_mincseries(tr, use_numba="vectorized")(0.3, w, p, vectorized, order, max_order)
            assert np.array_equal(scalar, vectorized, equal_nan=separation == 0.0), f"separation {separation}"


@pytest.mark.parametrize("precision", ["double", "dd", "mpfr"])
def test_masses_must_be_those_of_the_transform(precision):
    if precision != "double" and not HAS_GMPY2:
        pytest.skip("gmpy2 not installed")
    system, v, p, nodes = tight_triple()
    tr = JacobiTransform.from_system(system, nodes)
    w = tr.to_jacobi(v)
    for use_numba in (None, False) if precision == "double" else (None,):
        solver = TidesSolver(make_jacobi_mincseries(tr, use_numba=use_numba), 18, 4, precision=precision)
        solver.solve(w, p, 0.0, 1e-3, 1e-3)
        solver.solve(w, [2.0, *p[1:]], 0.0, 1e-3, 1e-3)         # another G is fine
        for wrong in ([1.0, 1.0, 0.5, 0.9], [1.0, 1.0, 0.5 * (1 + 1e-12), 0.8]):
            with pytest.raises(ValueError, match="masses in p"):
                solver.solve(w, wrong, 0.0, 1e-3, 1e-3)


# ---------------------------------------------------------------------------
# Other physics: traced generator (exotides.forces.jacobi_nbody_rhs)
# ---------------------------------------------------------------------------

# Cases for the tight triple (bodies A, B inner, C outer) and for the
# star-planet-moon template (body 1 the planet, 2 the moon): oblate body 1,
# drag on body 2 relative to body 0 (the template API takes the same).
PHYSICS_CASES = {
    "newtonian": {},
    "pn": {"relativity": "pn"},
    "eih": {"relativity": "eih"},
    "j2": {"oblate": {1: {"J2": 1e-2, "radius": 2e-3, "i": 0.3}}},
    "forces": {"forces": (linear_drag(2, 0, 1e-3),)},
}
PHYSICS_CASES["eih+j2+forces"] = {**PHYSICS_CASES["eih"], **PHYSICS_CASES["j2"], **PHYSICS_CASES["forces"]}


def physics_params(p, case, c=1e3):
    """``p`` with the parameters of ``PHYSICS_CASES[case]`` appended."""
    physics = PHYSICS_CASES[case]
    p = list(p)
    if "relativity" in physics:
        p = append_pn_params(p, c)
    if "oblate" in physics:
        p = append_zonal_params(p, physics["oblate"], n_bodies=3)
    if "forces" in physics:
        p = append_force_params(p, physics["forces"])
    return p


def physics_series(case, orbits=None, use_numba=None):
    physics = PHYSICS_CASES[case]
    return make_nbody_mincseries(3, relativity=physics.get("relativity"), oblate=list(physics.get("oblate", ())),
                                 forces=physics.get("forces", ()), use_numba=use_numba, orbits=orbits)


def assert_coefficients_match(barycentric, jacobi, tr, v, p, order, tol):
    """The series in Jacobi coordinates is the barycentric one transformed; returns the latter."""
    v, zero = np.asarray(v), v[0] * 0
    xb, xj = np.full((2, order + 7, len(v) + 1), zero, dtype=v.dtype)
    barycentric(0.0, v, p, xb, order, order + 6)
    jacobi(0.0, tr.to_jacobi(v), p, xj, order, order + 6)
    for k in range(order + 1):
        expected = tr.to_jacobi(xb[k, 1:])
        error = np.max(np.abs(xj[k, 1:] - expected)) / np.max(np.abs(expected))
        assert error < tol, f"order {k}: relative difference {float(error):.2e}"
    assert xj[1, 0] == 1
    return xb


@pytest.mark.parametrize("case", list(PHYSICS_CASES))
def test_coefficients_match_barycentric(case):
    system, v, p, nodes = tight_triple()
    tr = JacobiTransform.from_system(system, nodes)
    newtonian = np.zeros((21, 19))
    nbody_mincseries(0.0, v, p, newtonian, 14, 20, use_numba=False)
    if case == "newtonian":         # the hand-written generators too
        for use_numba in (True, False):
            assert_coefficients_match(_nbody_mincseries_core, make_jacobi_mincseries(tr, use_numba=use_numba),
                                      tr, v, p, 14, 1e-12)
    xb = assert_coefficients_match(physics_series(case), physics_series(case, orbits=tr.orbits),
                                   tr, v, physics_params(p, case), 14, 1e-12)
    # The terms beyond Newtonian gravity are really there.
    if case != "newtonian":
        effect = np.max(np.abs(xb[2, 1:] - newtonian[2, 1:])) / np.max(np.abs(newtonian[2, 1:]))
        assert effect > 1e-9, f"{case}: no visible effect ({effect:.2e})"


@pytest.mark.skipif(not HAS_GMPY2, reason="gmpy2 not installed")
def test_coefficients_match_barycentric_128_bits():
    system, v, p, nodes = tight_triple()
    with gmpy2.context(gmpy2.get_context(), precision=128):
        tr = JacobiTransform.from_system(system, nodes)
        exact = tr.as_mpfr()
        vm, pm = (np.array([gmpy2.mpfr(str(x)) for x in values], dtype=object) for values in (v, p))
        assert_coefficients_match(_nbody_mincseries_core, make_jacobi_mincseries(tr), tr, vm, pm, 10, 1e-30)
        for case in ("pn", "eih+j2+forces"):
            pm = np.array([gmpy2.mpfr(str(x)) for x in physics_params(p, case)], dtype=object)
            assert_coefficients_match(physics_series(case, use_numba=False),
                                      physics_series(case, orbits=exact.orbits, use_numba=False), exact, vm, pm, 8, 1e-30)


# ---------------------------------------------------------------------------
# Template API
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["binary_p_planet", "triple_star_s_planet_moon"])
def test_template_trajectories_agree(key):
    template = HierarchicalSystemTemplates.get(key)
    masses = [1.0 if t == "star" else (1e-3 if t == "planet" else 1e-5) for t in template.body_types]
    common = dict(tend=30.0, dt=3.0, tolrel=1e-13, tolabs=1e-13)
    _, bary, _, _ = HierarchicalSystemTemplates.solve_nbody(key, masses, **common)
    _, jac, _, _ = HierarchicalSystemTemplates.solve_nbody(key, masses, coordinates="jacobi", **common)
    difference = np.max(np.abs(jac - bary))
    print(f"{key}: max |jacobi - barycentric| = {difference:.2e}")
    assert difference < 1e-8


@pytest.mark.parametrize("case", ["pn", "eih+j2+forces"])
def test_template_physics_agree(case):
    key, masses = "star_planet_moon", [1.0, 1e-3, 1e-5]
    physics = dict(PHYSICS_CASES[case])
    if physics.pop("relativity", None):
        physics.update(physics=case.split("+")[0], speed_of_light=30.0)
    if "oblate" in physics:
        physics["oblateness"] = physics.pop("oblate")
    common = dict(tend=30.0, dt=3.0, tolrel=1e-13, tolabs=1e-13)
    _, newtonian, _, _ = HierarchicalSystemTemplates.solve_nbody(key, masses, coordinates="jacobi", **common)
    _, bary, _, _ = HierarchicalSystemTemplates.solve_nbody(key, masses, **common, **physics)
    _, jac, p_init, _ = HierarchicalSystemTemplates.solve_nbody(key, masses, coordinates="jacobi",
                                                                **common, **physics)
    difference = np.max(np.abs(jac - bary))
    effect = np.max(np.abs(bary - newtonian))
    print(f"{case}: max |jacobi - barycentric| = {difference:.2e}, effect of the physics {effect:.2e}")
    assert difference < 1e-8
    assert effect > 1e3 * difference
    assert len(p_init) == len(physics_params([1.0] + masses, case))   # G, masses, extra parameters


@pytest.mark.skipif(not HAS_GMPY2, reason="gmpy2 not installed")
def test_template_jacobi_arbitrary_precision():
    key, masses = "star_planet_moon", [1.0, 1e-3, 1e-5]
    common = dict(tend=0.5, dt=0.5, tolrel=1e-28, tolabs=1e-28, maxord=40, is_mpfr=True)
    with gmpy2.context(gmpy2.get_context(), precision=128):
        _, bary, _, _ = HierarchicalSystemTemplates.solve_hierarchy(key, masses, **common)
        _, jac, _, _ = HierarchicalSystemTemplates.solve_hierarchy(key, masses, coordinates="jacobi", **common)
        difference = max(abs(a - b) for a, b in zip(jac[-1], bary[-1]))
    assert jac.dtype == object and isinstance(jac[-1, 0], gmpy2.mpfr)
    print(f"128 bits: max |jacobi - barycentric| = {float(difference):.2e}")
    assert difference < 1e-24


# ---------------------------------------------------------------------------
# Accuracy for a tight inner orbit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", ["newtonian", "j2"])
def test_tight_inner_binary_energy(case):
    """Newtonian gravity (hand-written generators), and the inner companion oblate (traced ones)."""
    system, v, p, nodes = tight_triple()
    tr = JacobiTransform.from_system(system, nodes)
    oblate = PHYSICS_CASES[case].get("oblate")
    if oblate:
        series = physics_series(case), physics_series(case, orbits=tr.orbits)
    else:
        series = nbody_mincseries, make_jacobi_mincseries(tr)
    p = physics_params(p, case)
    tend = 2.0 * math.pi * math.sqrt(1.0 / 2.3)   # one outer orbit, ~800 inner ones
    errors = []
    for f, y0, groups in zip(series, (v, tr.to_jacobi(v)), (None, tr.error_groups())):
        solver = TidesSolver(f, 18, len(p), tolrel=1e-15, tolabs=1e-15, error_groups=groups)
        states = solver.solve(y0, p, 0.0, tend, tend / 10)[1]
        # Energy from the Jacobi vectors, so that measuring it does not add
        # the barycentric cancellation being tested.
        states = states if groups else tr.to_jacobi(states)
        energy = tr.energy(states, 1.0)
        if oblate:
            energy = energy + zonal_potential_energy(tr.to_barycentric(states), p[1:4], 1.0, oblate)
        errors.append(np.max(np.abs(energy / energy[0] - 1.0)))
    print(f"{case}: max relative energy error {errors[0]:.2e} barycentric, {errors[1]:.2e} Jacobi")
    assert errors[1] < errors[0] / 5.0 and errors[1] < 1e-13

    # Sanity: the Jacobi energy agrees with the barycentric formula.
    e_bary = compute_energy(v, p[1:4], 1.0)
    assert abs(tr.energy(tr.to_jacobi(v), 1.0) / e_bary - 1.0) < 1e-12


if __name__ == "__main__":
    test_transform_quadruple()
    test_tree_from_template()
    for case in PHYSICS_CASES:
        test_coefficients_match_barycentric(case)
    for case in ("newtonian", "j2"):
        test_tight_inner_binary_energy(case)
