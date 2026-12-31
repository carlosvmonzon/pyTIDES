"""
tests/physics/test_zonal.py

Verification of oblate bodies (zonal harmonics, src/exotides/zonal.py).

Checks:
1. The generated accelerations are minus the gradient of the potential
   energy (``zonal_potential_energy``) over the mass, by central finite
   differences, for three bodies of which two are oblate with different,
   tilted spin axes (this covers the reaction on the oblate bodies), for
   harmonics up to J8 and with degrees left out.
2. Conservation, with J2 to J6: total energy, linear momentum and
   the angular momentum along the spin axis are conserved, while the
   components perpendicular to it are not (the bulge exerts a torque).
3. Secular rates: the node and the argument of pericentre of an inclined
   orbit around an oblate body drift at the first-order analytic rates,
   evaluated at the mean elements of the integrated orbit.
4. Spin-axis orientation: a system with tilted spin axis gives the same
   trajectory as its rotated copy with the axis along z.
5. A sun-synchronous Earth orbit (real J2 and radius, 700 km altitude)
   precesses at 360 degrees per year.
6. Through the hierarchy templates: a moon around an oblate planet, with
   the star present, shows the J2 nodal regression; invalid combinations
   raise.
7. Arbitrary precision: the generator gives the same coefficients with
   gmpy2.mpfr as in double precision.
8. Combined with relativity (physics="pn" or "eih"): with J2 = 0 the
   generators reproduce nbody_pn_mincseries and eih_mincseries; the J2 and
   relativistic precessions add (for a test particle with "pn", for
   comparable masses with "eih"); and Mercury's perihelion advance gains
   the analytic contribution of the solar J2 (about 0.028 arcsec per
   century) on top of the relativistic 43.
9. Harmonics above J2: J3, J4 and J5, one at a time, drive e, i, the node
   and the pericentre at the rates of Lagrange's planetary equations with
   the potential averaged by quadrature (long-period variations of e and i
   included); and the apsidal and nodal rates of a close moon of
   Jupiter match the epicyclic frequencies with J2, J4 and J6.
10. The harmonics work through every entry point (Jacobi coordinates,
    double-double, the close-approach integrator, variational equations),
    and the averaged models, which only have J2, reject them.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from exotides.analysis.secular import SecularTriple
from exotides.analysis.variational import VariationalSystem
from exotides.core import HAS_GMPY2, TidesSolver, gmpy2
from exotides.hierarchy import HierarchicalSystemTemplates
from exotides.zonal import (
    append_zonal_params,
    j2_secular_rates,
    make_zonal_mincseries,
    spin_axis,
    zonal_param_count,
    zonal_potential_energy,
    zonal_structure,
)
from exotides.integrators.close_approach import CloseApproachIntegrator
from exotides.nbody import compute_energy, nbody_pn_mincseries, unpack_state
from exotides.relativity import append_pn_params, eih_mincseries

# tests/ on sys.path for the shared helpers package, also when this file runs as a script.
_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from helpers import (  # noqa: E402
    build_system,
    build_two_body_system,
    node_and_aop,
    node_and_aop_rates,
    precession_rate,
)

SOLVER = dict(tolrel=1e-13, tolabs=1e-13, maxord=28, minord=8)


def mean_elements(states, mu, body_idx=1, parent_idx=0, axis=(0.0, 0.0, 1.0)):
    """
    Time averages of the osculating a, e and inclination (from the
    equator of ``axis``). J2 adds short-period terms of relative size
    J2 (R/a)^2 to the osculating elements, so the initial osculating a can
    differ from the mean one by that much; since the rates scale as
    a^-3.5, the first-order theory has to be evaluated at the mean
    elements.
    """
    positions, velocities = unpack_state(states)
    r = positions[:, body_idx] - positions[:, parent_idx]
    v = velocities[:, body_idx] - velocities[:, parent_idx]
    r_norm = np.linalg.norm(r, axis=1)
    a = 1.0 / (2.0 / r_norm - np.einsum("ij,ij->i", v, v) / mu)
    h = np.cross(r, v)
    ecc = np.cross(v, h) / mu - r / r_norm[:, None]
    inc = np.arccos(h @ np.asarray(axis, dtype=np.float64) / np.linalg.norm(h, axis=1))
    return a.mean(), np.linalg.norm(ecc, axis=1).mean(), inc.mean()


def three_body_setup():
    """Star, oblate planet and a moon on inclined orbits, with two oblate bodies."""
    v_init, p_init, _ = build_system([
        {"name": "Star", "mass": 1.0},
        {"name": "Planet", "mass": 1.0e-3, "parent_name": "Star",
         "elements": {"a": 1.0, "e": 0.05, "i": 0.1, "lan": 0.2, "aop": 0.3, "ta": 0.4}},
        {"name": "Moon", "mass": 1.0e-5, "parent_name": "Planet",
         "elements": {"a": 0.01, "e": 0.1, "i": 0.5, "lan": 1.0, "aop": 2.0, "ta": 3.0}},
    ])
    oblateness = {
        0: {"J2": 2.0e-4, "radius": 0.05, "i": 0.12, "lan": 0.7},
        1: {"J2": 1.5e-2, "radius": 2.0e-3, "axis": (0.1, -0.2, 1.0)},
    }
    return v_init, p_init, oblateness, [1.0, 1.0e-3, 1.0e-5]


def accelerations(generator, v, p):
    """Order-1 velocity coefficients, i.e. the accelerations, one row per body."""
    n = len(v) // 6
    XVAR = np.zeros((3, 6 * n + 1))
    generator(0.0, v, p, XVAR, 1, 2)
    return np.array([XVAR[1, 6 * i + 4:6 * i + 7] for i in range(n)])


def minus_gradient_over_mass(potential, state, masses, h=1e-7):
    """-(1/m_i) dV/dr_i by central differences, one row per body."""
    n = len(masses)
    result = np.empty((n, 3))
    for i in range(n):
        for c in range(3):
            plus, minus = np.array(state, dtype=np.float64), np.array(state, dtype=np.float64)
            plus[6 * i + c] += h
            minus[6 * i + c] -= h
            result[i, c] = -(potential(plus) - potential(minus)) / (2.0 * h) / masses[i]
    return result


@pytest.mark.parametrize("harmonics", [{2: 0.1}, {2: 0.1, 4: -0.05, 6: 0.03}, {2: 0.1, 3: 0.2, 8: 0.4}])
def test_accelerations_are_minus_potential_gradient(harmonics):
    """
    The zonal accelerations alone (generator with the harmonics minus the
    same one with zero coefficients) against -grad(U)/m, for two oblate
    bodies with tilted axes and bulges large enough for the finite
    differences to resolve every degree.
    """
    v_init, p_init, _, masses = three_body_setup()

    def specification(factor):
        values = {f"J{n}": factor * value for n, value in harmonics.items()}
        return {0: {**values, "radius": 0.5, "axis": (0.3, -0.4, 0.8)}, 1: {**values, "radius": 5e-3, "i": 0.4, "lan": 0.9}}

    oblateness = specification(1.0)
    generator = make_zonal_mincseries(3, oblateness)
    difference = (accelerations(generator, v_init, append_zonal_params(p_init, oblateness))
                  - accelerations(generator, v_init, append_zonal_params(p_init, specification(0.0))))
    expected = minus_gradient_over_mass(
        lambda state: zonal_potential_energy(state, masses, 1.0, oblateness), v_init, masses)
    worst = np.max(np.linalg.norm(difference - expected, axis=1) / np.linalg.norm(expected, axis=1))
    assert worst < 1e-5, f"harmonics {harmonics}: worst relative difference {worst:.2e}"


def test_conservation_with_fixed_axis():
    """Energy, momentum and the angular momentum along the spin axis; the bulge's torque changes the rest of it."""
    masses, axis = [1.0, 0.01], np.array(spin_axis(0.3, 1.1))
    oblateness = {0: {"J2": 1e-2, "J3": 2e-3, "J4": -3e-3, "J6": 1e-3, "radius": 0.5, "axis": axis}}
    v_init, p_init, _ = build_two_body_system(mass_star=1.0, mass_planet=0.01, a=1.0, e=0.2, i=0.8, lan=0.4, aop=0.9)
    p = append_zonal_params(p_init, oblateness)
    period = 2.0 * math.pi / math.sqrt(1.01)
    solver = TidesSolver(mincseries_func=make_zonal_mincseries(2, oblateness), nvar=12, npar=len(p), **SOLVER)
    _, states = solver.solve(v_init, p, tini=0.0, tend=50 * period, dt=period / 5.0)

    energy = compute_energy(states, masses, 1.0) + zonal_potential_energy(states, masses, 1.0, oblateness)
    positions, velocities = unpack_state(states)
    momentum = np.einsum("i,tic->tc", masses, velocities)
    L = sum(m * np.cross(positions[:, i], velocities[:, i]) for i, m in enumerate(masses))
    L_axis, L_norm = L @ axis, np.linalg.norm(L[0])
    perpendicular = L - np.outer(L_axis, axis)

    energy_error = np.max(np.abs(energy / energy[0] - 1.0))
    axial_error = np.max(np.abs(L_axis - L_axis[0])) / L_norm
    perpendicular_change = np.max(np.linalg.norm(perpendicular - perpendicular[0], axis=1)) / L_norm
    print(f"J2-J6, 50 orbits: energy {energy_error:.2e}, L along axis {axial_error:.2e}, "
          f"L perpendicular changes by {perpendicular_change:.2e}")
    assert energy_error < 1e-11
    assert axial_error < 1e-11
    assert np.max(np.abs(momentum - momentum[0])) < 1e-14
    assert perpendicular_change > 1e-2


def test_secular_rates_match_first_order_theory():
    J2, R, a, e = 1e-3, 0.5, 1.0, 0.1
    m_sat = 0.01
    mu = 1.0 + m_sat
    period = 2.0 * math.pi * math.sqrt(a ** 3 / mu)
    oblateness = {0: {"J2": J2, "radius": R}}
    for inc in (0.3, 0.9, 2.0):
        v_init, p_init, _ = build_two_body_system(mass_star=1.0, mass_planet=m_sat, a=a, e=e,
                                                  i=inc, lan=0.3, aop=0.5)
        p = append_zonal_params(p_init, oblateness)
        solver = TidesSolver(mincseries_func=make_zonal_mincseries(2, oblateness), nvar=12, npar=len(p), **SOLVER)
        t_hist, states = solver.solve(v_init, p, tini=0.0, tend=100 * period, dt=period / 10.0)
        node_rate, aop_rate = node_and_aop_rates(t_hist, states, mu)
        node_ref, aop_ref = j2_secular_rates(mu, *mean_elements(states, mu), J2, R)
        # First-order theory: the relative error is a few times J2 (R/a)^2 = 2.5e-4.
        assert abs(node_rate / node_ref - 1.0) < 3e-3, f"i={inc}: node rate ratio {node_rate / node_ref:.5f}"
        assert abs(aop_rate / aop_ref - 1.0) < 3e-3, f"i={inc}: pericentre rate ratio {aop_rate / aop_ref:.5f}"
        print(f"i={inc}: node {node_rate / node_ref:.5f}, pericentre {aop_rate / aop_ref:.5f} (ratio to theory)")


def rotation_matrix(axis, angle):
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * K @ K


def test_tilted_axis_equals_rotated_system():
    v_init, p_init, oblateness, _ = three_body_setup()
    Q = rotation_matrix((0.3, -0.5, 0.8), 0.9)

    def rotate_state(state):
        out = np.array(state, dtype=np.float64)
        for i in range(len(out) // 3):
            out[3 * i:3 * i + 3] = Q @ out[3 * i:3 * i + 3]
        return out

    def rotate_spec(spec):
        rotated = {}
        for idx, body in spec.items():
            axis = body["axis"] if "axis" in body else spin_axis(body.get("i", 0.0), body.get("lan", 0.0))
            rotated[idx] = {"J2": body["J2"], "radius": body["radius"], "axis": tuple(Q @ np.asarray(axis))}
        return rotated

    tend = 2.0 * math.pi * 0.01 ** 1.5 / math.sqrt(1.0e-3) * 20  # 20 moon orbits
    runs = []
    for v0, spec in ((v_init, oblateness), (rotate_state(v_init), rotate_spec(oblateness))):
        p = append_zonal_params(p_init, spec)
        solver = TidesSolver(mincseries_func=make_zonal_mincseries(3, spec), nvar=18, npar=len(p), **SOLVER)
        _, states = solver.solve(v0, p, tini=0.0, tend=tend, dt=tend / 20.0)
        runs.append(states)
    rotated_first = np.array([rotate_state(s) for s in runs[0]])
    moon_first = rotated_first[:, 12:15] - rotated_first[:, 6:9]
    moon_second = runs[1][:, 12:15] - runs[1][:, 6:9]
    difference = np.max(np.linalg.norm(moon_first - moon_second, axis=1)) / 0.01
    assert difference < 1e-9, f"tilted vs rotated system: moon orbit differs by {difference:.2e} (relative to its a)"
    print(f"tilted axis vs rotated system: {difference:.2e}")


# Earth in units of km and s, with G = 1 (the mass is GM in km^3/s^2).
GM_EARTH = 398600.4418
R_EARTH = 6378.137
J2_EARTH = 1.08262668e-3
TROPICAL_YEAR_S = 365.2422 * 86400.0


def test_sun_synchronous_orbit():
    """
    A 700 km sun-synchronous orbit: the inclination is chosen so that the
    first-order J2 nodal rate is 360 degrees per tropical year. The
    integrated nodal rate matches the first-order rate at the mean elements
    to 0.1%, and 360 degrees per year to 0.5% (the mean semi-major axis is
    about 0.13% below the initial osculating one used in the design).
    """
    a, e = R_EARTH + 700.0, 1.0e-3
    target = 2.0 * math.pi / TROPICAL_YEAR_S
    n = math.sqrt(GM_EARTH / a ** 3)
    cos_i = -target / (1.5 * n * J2_EARTH * (R_EARTH / (a * (1.0 - e * e))) ** 2)
    inc = math.acos(cos_i)

    satellite = 1.0e-12 * GM_EARTH
    v_init, p_init, _ = build_two_body_system(mass_star=GM_EARTH, mass_planet=satellite, a=a, e=e, i=inc)
    oblateness = {0: {"J2": J2_EARTH, "radius": R_EARTH}}
    p = append_zonal_params(p_init, oblateness)
    period = 2.0 * math.pi / n
    solver = TidesSolver(mincseries_func=make_zonal_mincseries(2, oblateness), nvar=12, npar=len(p), **SOLVER)
    t_hist, states = solver.solve(v_init, p, tini=0.0, tend=10 * 86400.0, dt=period / 10.0)
    mu = GM_EARTH + satellite
    node_rate, _ = node_and_aop_rates(t_hist, states, mu)
    node_ref, _ = j2_secular_rates(mu, *mean_elements(states, mu), J2_EARTH, R_EARTH)
    assert abs(node_rate / node_ref - 1.0) < 2e-3, f"node rate vs theory at mean elements: {node_rate / node_ref:.5f}"
    degrees_per_day = math.degrees(node_rate) * 86400.0
    expected = 360.0 / 365.2422
    assert abs(degrees_per_day / expected - 1.0) < 1e-2, (
        f"sun-synchronous node rate {degrees_per_day:.5f} deg/day vs {expected:.5f}"
    )
    print(f"sun-synchronous orbit (i = {math.degrees(inc):.3f} deg): {degrees_per_day:.5f} deg/day vs {expected:.5f}")


def test_moon_of_oblate_planet_through_template():
    key = "star_planet_moon"
    masses = [1.0, 1.0e-3, 1.0e-8]
    a_moon, e_moon, i_moon = 1.5e-3, 0.05, 0.5
    elements = {
        0: None,
        1: {"a": 1.0, "e": 0.0, "i": 0.0, "lan": 0.0, "aop": 0.0, "ta": 0.0},
        2: {"a": a_moon, "e": e_moon, "i": i_moon, "lan": 0.4, "aop": 0.6, "ta": 0.0},
    }
    J2, R = 1.0e-2, 2.5e-4  # J2 (R/a)^2 ~ 2.8e-4
    mu_moon = masses[1] + masses[2]
    moon_period = 2.0 * math.pi * math.sqrt(a_moon ** 3 / mu_moon)
    rates = {}
    for label, oblateness in (("newtonian", None), ("j2", {1: {"J2": J2, "radius": R}})):
        t_hist, states, p_init, _ = HierarchicalSystemTemplates.solve_nbody(
            key, masses, elements=elements, tend=60 * moon_period, dt=moon_period / 10.0,
            oblateness=oblateness, **SOLVER,
        )
        rates[label] = node_and_aop_rates(t_hist, states, mu_moon, body_idx=2, parent_idx=1)[0]
    assert len(p_init) == 1 + 3 + 5

    node_ref, _ = j2_secular_rates(
        mu_moon, *mean_elements(states, mu_moon, body_idx=2, parent_idx=1), J2, R)
    ratio = (rates["j2"] - rates["newtonian"]) / node_ref
    # The star's tide on the moon is ~1% of the J2 effect here; what is left
    # after subtracting the Newtonian run is its coupling with J2, plus the
    # second-order J2 terms.
    assert abs(ratio - 1.0) < 5e-3, f"J2 nodal regression of the moon: ratio {ratio:.5f}"
    print(f"moon of an oblate planet: nodal rate ratio {ratio:.5f}")


def test_invalid_oblateness_raises():
    elements = {1: {"a": 1.0, "e": 0.1, "i": 0.0, "lan": 0.0, "aop": 0.0, "ta": 0.0}}
    run = dict(elements=elements, tend=0.1, dt=0.1)
    good = {0: {"J2": 1e-3, "radius": 0.1}}
    for physics in ("pn", "eih"):
        with pytest.raises(ValueError, match="speed_of_light"):
            HierarchicalSystemTemplates.solve_nbody("star_planet", [1.0, 1e-3], physics=physics,
                                                    oblateness=good, **run)
    with pytest.raises(ValueError, match="relativity must be one of"):
        make_zonal_mincseries(2, good, relativity="gr")
    # The J2 generator is compiled by the tape interpreter: use_numba works.
    _, compiled, _, _ = HierarchicalSystemTemplates.solve_nbody("star_planet", [1.0, 1e-3], use_numba=True,
                                                                oblateness=good, **run)
    _, python, _, _ = HierarchicalSystemTemplates.solve_nbody("star_planet", [1.0, 1e-3], use_numba=False,
                                                              oblateness=good, **run)
    assert np.max(np.abs(compiled - python)) < 1e-14
    for bad, message in (
        ({5: {"J2": 1e-3, "radius": 0.1}}, "not one of"),
        ({0: {"J2": 1e-3}}, "required"),
        ({0: {"J2": 1e-3, "radius": 0.1, "axis": (0, 0, 1), "i": 0.2}}, "either"),
        ({0: {"J2": 1e-3, "radius": 0.1, "axis": (0, 0, 0)}}, "nonzero"),
        ({0: {"J2": 1e-3, "radius": 0.1, "obliquity": 0.2}}, "unknown"),
        ({0: {"radius": 0.1}}, "required"),
        ({0: {"J1": 1e-3, "radius": 0.1}}, "unknown"),
    ):
        with pytest.raises(ValueError, match=message):
            HierarchicalSystemTemplates.solve_nbody("star_planet", [1.0, 1e-3], oblateness=bad, **run)


def test_arbitrary_precision_coefficients():
    if not HAS_GMPY2:
        pytest.skip("gmpy2 is not installed")
    v_init, p_init, oblateness, _ = three_body_setup()
    p = append_zonal_params(p_init, oblateness)
    generator = make_zonal_mincseries(3, oblateness)
    order = 12
    XVAR = np.zeros((order + 1, 19))
    generator(0.0, v_init, p, XVAR, order, order)

    context = gmpy2.get_context()
    saved = context.precision
    context.precision = 128
    try:
        v_mp = [gmpy2.mpfr(float(x)) for x in v_init]
        p_mp = [gmpy2.mpfr(float(x)) for x in p]
        XVAR_mp = np.empty((order + 1, 19), dtype=object)
        XVAR_mp.fill(gmpy2.mpfr(0))
        generator(gmpy2.mpfr(0), v_mp, p_mp, XVAR_mp, order, order)
        assert all(isinstance(x, gmpy2.mpfr) for x in XVAR_mp.flat)
        reference = np.array([[float(x) for x in row] for row in XVAR_mp])
    finally:
        context.precision = saved
    scale = np.max(np.abs(reference), axis=1, keepdims=True)
    worst = np.max(np.abs(XVAR - reference) / scale)
    assert worst < 1e-12, f"double vs 128-bit coefficients: worst relative difference {worst:.2e}"
    print(f"double vs 128-bit coefficients: {worst:.2e}")


# ---------------------------------------------------------------------------
# Combined with relativity
# ---------------------------------------------------------------------------

def test_zero_j2_reproduces_relativistic_generators():
    """
    With J2 = 0, the combined generators give the coefficients of
    nbody_pn_mincseries and eih_mincseries. Two of the three masses are
    equal, so the pairwise correction applies both ways to that pair.
    """
    v_init, p_init, _ = build_system([
        {"name": "A", "mass": 1.0},
        {"name": "B", "mass": 1.0, "parent_name": "A",
         "elements": {"a": 10.0, "e": 0.2, "i": 0.1, "lan": 0.2, "aop": 0.3, "ta": 0.4}},
        {"name": "P", "mass": 1.0e-3, "parent_name": "A",
         "elements": {"a": 1.0, "e": 0.1, "i": 0.3, "lan": 1.0, "aop": 2.0, "ta": 3.0}},
    ])
    p_rel = append_pn_params(p_init, 50.0)
    no_j2 = {0: {"J2": 0.0, "radius": 0.1, "i": 0.2}}
    order = 15
    worst = {}
    for relativity, reference in (("pn", nbody_pn_mincseries), ("eih", eih_mincseries)):
        X_ref = np.zeros((order + 1, 19))
        reference(0.0, v_init, p_rel, X_ref, order, order)
        X_j2 = np.zeros((order + 1, 19))
        generator = make_zonal_mincseries(3, no_j2, relativity=relativity)
        generator(0.0, v_init, append_zonal_params(p_rel, no_j2, n_bodies=3), X_j2, order, order)
        scale = np.max(np.abs(X_ref), axis=1, keepdims=True)
        worst[relativity] = np.max(np.abs(X_j2 - X_ref) / scale)
        assert worst[relativity] < 1e-13, f"{relativity}: J2 = 0 vs reference, {worst[relativity]:.2e}"
    print(f"J2 = 0 vs relativistic generators: pn {worst['pn']:.2e}, eih {worst['eih']:.2e}")


def template_precession_per_orbit(m2, physics, oblateness, c_light=100.0, n_orbits=30):
    """Apsidal precession per orbit of an equatorial star_planet orbit, through the template API."""
    a, e = 1.0, 0.3
    total = 1.0 + m2
    period = 2.0 * math.pi * math.sqrt(a ** 3 / total)
    extra = {} if physics == "newtonian" else {"speed_of_light": c_light}
    t_hist, states, p_init, _ = HierarchicalSystemTemplates.solve_nbody(
        "star_planet", [1.0, m2],
        elements={0: None, 1: {"a": a, "e": e, "i": 0.0, "lan": 0.0, "aop": 0.0, "ta": 0.0}},
        tend=n_orbits * period, dt=period / 20.0, physics=physics, oblateness=oblateness,
        tolrel=1e-14, tolabs=1e-14, maxord=28, minord=8, **extra,
    )
    positions, velocities = unpack_state(states)
    return precession_rate(t_hist, positions, velocities, total) * period, p_init


@pytest.mark.parametrize("physics, m2", [("pn", 1.0e-6), ("eih", 0.5)])
def test_relativistic_and_j2_precessions_add(physics, m2):
    """
    Equatorial orbit around an oblate body, with c = 100: the precession
    with both effects is the sum of the J2-only and relativity-only ones,
    up to cross terms of relative order (v/c)^2 = 1e-4. "pn" with a test
    particle, "eih" with a comparable-mass pair (1 : 0.5).
    """
    J2, R = 1.0e-3, 0.3
    oblate = {0: {"J2": J2, "radius": R}}
    j2_only, _ = template_precession_per_orbit(m2, "newtonian", oblate)
    relativity_only, _ = template_precession_per_orbit(m2, physics, None)
    both, p_init = template_precession_per_orbit(m2, physics, oblate)
    assert len(p_init) == 1 + 2 + 1 + 5, "p = [G, m0, m1, c, J2, R, kx, ky, kz]"

    mismatch = (both - j2_only - relativity_only) / both
    assert abs(mismatch) < 1e-3, f"{physics}: combined precession differs from the sum by {mismatch:.2e}"
    node_rate, aop_rate = j2_secular_rates(1.0 + m2, 1.0, 0.3, 0.0, J2, R)
    j2_analytic = (node_rate + aop_rate) * 2.0 * math.pi / math.sqrt(1.0 + m2)
    j2_part = (both - relativity_only) / j2_analytic
    assert abs(j2_part - 1.0) < 1e-2, f"{physics}: J2 part of the combined precession, ratio {j2_part:.5f}"
    print(f"{physics} + J2 (m2 = {m2}): combined minus sum {mismatch:.2e}, J2 part ratio {j2_part:.5f}")


# Sun-Mercury, in units G = 1, M_sun, au and yr/(2 pi) (see test_eih.py),
# with the solar J2 and equatorial radius; Mercury's orbit is placed in the
# solar equator (the real inclination, about 3.4 degrees, changes the J2
# part by less than 1%).
AU_KM = 149597870.7
YEAR_S = 365.25 * 86400.0
C_REAL = 299792.458 / (2.0 * math.pi * AU_KM / YEAR_S)
MERCURY = dict(mass=1.6601e-7, a=0.387098, e=0.205630)
SUN = dict(J2=2.2e-7, radius=696000.0 / AU_KM)
ARCSEC = 180.0 / math.pi * 3600.0


def mercury_perihelion_eih(j2, n_orbits=50):
    """Perihelion advance of Mercury in arcsec per century with EIH and a solar J2."""
    m, a, e = MERCURY["mass"], MERCURY["a"], MERCURY["e"]
    v_init, p_init, _ = build_two_body_system(mass_star=1.0, mass_planet=m, a=a, e=e)
    oblate = {0: {"J2": j2, "radius": SUN["radius"]}}
    p = append_zonal_params(append_pn_params(p_init, C_REAL), oblate, n_bodies=2)
    period = 2.0 * math.pi * math.sqrt(a ** 3 / (1.0 + m))
    solver = TidesSolver(mincseries_func=make_zonal_mincseries(2, oblate, relativity="eih"), nvar=12,
                         npar=len(p), tolrel=1e-15, tolabs=1e-15, maxord=30, minord=10)
    t_hist, states = solver.solve(v_init, p, tini=0.0, tend=n_orbits * period, dt=period / 20.0)
    positions, velocities = unpack_state(states)
    return precession_rate(t_hist, positions, velocities, 1.0 + m) * 200.0 * math.pi * ARCSEC


def test_mercury_with_solar_j2():
    """
    The solar J2 adds about 0.028 arcsec per century to Mercury's
    relativistic 43: the difference between runs with and without it
    matches the analytic J2 rate.
    """
    relativistic = mercury_perihelion_eih(0.0)
    combined = mercury_perihelion_eih(SUN["J2"])
    m, a, e = MERCURY["mass"], MERCURY["a"], MERCURY["e"]
    node_rate, aop_rate = j2_secular_rates(1.0 + m, a, e, 0.0, SUN["J2"], SUN["radius"])
    analytic = (node_rate + aop_rate) * 200.0 * math.pi * ARCSEC
    j2_part = combined - relativistic
    assert abs(j2_part / analytic - 1.0) < 1e-2, f"solar J2 part {j2_part:.5f} vs analytic {analytic:.5f} arcsec/century"
    print(f"Mercury (arcsec/century): EIH {relativistic:.5f}, EIH + solar J2 {combined:.5f}, "
          f"J2 part {j2_part:.5f} vs analytic {analytic:.5f}")


@pytest.mark.parametrize("coordinates", ["barycentric", "jacobi"])
def test_oblateness_is_keyed_like_the_masses(coordinates):
    """A template whose moon (3) orbits the inner planet (1): the tree visits it before the outer planet (2)."""
    key, masses = "star_two_planets_inner_moon", [1.0, 1e-3, 2e-3, 1e-6]
    oblateness = {2: {"J2": 0.5, "radius": 0.05, "i": 0.3}}
    options = dict(tend=2.0, dt=0.5, tolrel=1e-13, tolabs=1e-13)
    _, states, p, _ = HierarchicalSystemTemplates.solve_nbody(
        key, masses, oblateness=oblateness, coordinates=coordinates, **options)
    v0, p0, _ = HierarchicalSystemTemplates.initial_conditions(key, masses)
    assert list(p0[1:]) == masses
    solver = TidesSolver(make_zonal_mincseries(4, (2,)), 24, len(p), tolrel=1e-13, tolabs=1e-13)
    _, expected = solver.solve(v0, append_zonal_params(p0, oblateness), 0.0, 2.0, 0.5)
    assert np.max(np.abs(states - expected)) < 1e-10


# ---------------------------------------------------------------------------
# Harmonics above J2
# ---------------------------------------------------------------------------

def test_zonal_structure():
    spec = {1: {"J4": -1e-3, "J2": 1e-2, "radius": 0.1}, 0: {"J3": 1e-5, "radius": 0.2}}
    structure = ((0, (3,)), (1, (2, 4)))
    assert zonal_structure(spec, 2) == structure == zonal_structure(structure, 2)
    assert zonal_structure([1, (0, (4, 2))], 2) == ((0, (2, 4)), (1, (2,)))
    assert zonal_structure((), 2) == zonal_structure({}, 2) == ()
    assert zonal_param_count(structure) == 5 + 6
    p = append_zonal_params([1.0, 1.0, 0.5], spec)
    assert list(p[3:]) == [1e-5, 0.2, 0.0, 0.0, 1.0, 1e-2, -1e-3, 0.1, 0.0, 0.0, 1.0]
    for bad in ([0, 0], [2], [(0, (1, 2))], [(0, ())], [(0, (2, 2))]):
        with pytest.raises(ValueError):
            zonal_structure(bad, 2)


def test_potential_energy_closed_forms():
    """On the axis P_n = 1; on the equator P_4 = 3/8 and P_3 = 0."""
    state = np.zeros(12)
    state[6:9] = (0.0, 0.0, 2.0)
    spec = {0: {"J3": 0.1, "J4": 0.2, "radius": 1.0}}
    assert np.isclose(zonal_potential_energy(state, [3.0, 0.5], 2.0, spec), 1.5 * (0.1 / 8 + 0.2 / 16), rtol=1e-14)
    state[6:9] = (2.0, 0.0, 0.0)
    assert np.isclose(zonal_potential_energy(state, [3.0, 0.5], 2.0, spec), 1.5 * 0.2 / 16 * 3 / 8, rtol=1e-14)


def averaged_rates(degree, jn, radius, a, e, inc, aop):
    """
    (de/dt, di/dt, dnode/dt, daop/dt) for mu = 1 from Lagrange's planetary
    equations, with the disturbing function averaged by quadrature over the
    mean anomaly and differentiated by central differences.
    """
    E = 2.0 * math.pi * np.arange(256) / 256

    def disturbing(e, inc, aop):
        r = a * (1.0 - e * np.cos(E))
        f = 2.0 * np.arctan2(math.sqrt(1.0 + e) * np.sin(E / 2), math.sqrt(1.0 - e) * np.cos(E / 2))
        legendre = np.polynomial.legendre.Legendre.basis(degree)(math.sin(inc) * np.sin(f + aop))
        return np.mean(-jn * radius ** degree * r ** -(degree + 1.0) * legendre * (1.0 - e * np.cos(E)))

    h = 1e-5
    d_e = (disturbing(e + h, inc, aop) - disturbing(e - h, inc, aop)) / (2 * h)
    d_i = (disturbing(e, inc + h, aop) - disturbing(e, inc - h, aop)) / (2 * h)
    d_w = (disturbing(e, inc, aop + h) - disturbing(e, inc, aop - h)) / (2 * h)
    na2, eta = math.sqrt(a), math.sqrt(1.0 - e * e)
    node = d_i / (na2 * eta * math.sin(inc))
    return (-eta / (na2 * e) * d_w, math.cos(inc) / (na2 * eta * math.sin(inc)) * d_w, node,
            eta / (na2 * e) * d_e - math.cos(inc) * node)


@pytest.mark.parametrize("degree", [3, 4, 5])
def test_mean_rates_of_each_harmonic(degree):
    """
    Changes over 20 orbits of the elements averaged over one orbit. Unlike J2,
    these harmonics also change e and i, periodically with the argument of
    pericentre, which barely moves in 20 orbits.
    """
    a, e, inc, node, aop, jn, radius = 1.0, 0.3, 0.8, 0.3, 0.5, 1e-6, 0.5
    period, samples = 2.0 * math.pi, 64
    v_init, p_init, _ = build_two_body_system(mass_star=1.0, mass_planet=1e-15, a=a, e=e, i=inc, lan=node, aop=aop)
    oblateness = {0: {f"J{degree}": jn, "radius": radius}}
    p = append_zonal_params(p_init, oblateness)
    solver = TidesSolver(mincseries_func=make_zonal_mincseries(2, oblateness), nvar=12, npar=len(p),
                         tolrel=1e-15, tolabs=1e-15, maxord=30, minord=8)
    t_hist, states = solver.solve(v_init, p, tini=0.0, tend=21 * period, dt=period / samples)
    positions, velocities = unpack_state(states)
    r, v = positions[:, 1] - positions[:, 0], velocities[:, 1] - velocities[:, 0]
    h = np.cross(r, v)
    ecc = np.linalg.norm(np.cross(v, h) - r / np.linalg.norm(r, axis=1)[:, None], axis=1)
    inclination = np.arccos(h[:, 2] / np.linalg.norm(h, axis=1))
    elements = np.array([ecc, inclination, *node_and_aop(t_hist, states, 1.0)])
    measured = (elements[:, 20 * samples:21 * samples].mean(axis=1) - elements[:, :samples].mean(axis=1)) / (20 * period)
    expected = np.array(averaged_rates(degree, jn, radius, a, e, inc, aop))
    print(f"J{degree}: rates / J{degree} {measured / jn}, theory {expected / jn}")
    assert np.max(np.abs(measured - expected)) < 2e-3 * np.max(np.abs(expected))
    assert np.min(np.abs(expected[:2])) > 1e-2 * np.max(np.abs(expected))


JUPITER = {"J2": 1.4697e-2, "J4": -5.87e-4, "J6": 3.4e-5}


def test_close_moon_of_jupiter():
    """
    Precession of an almost circular, almost equatorial orbit at 1.8 radii
    (Metis) against the epicyclic frequencies (Murray & Dermott 1999, sec.
    6.11), exact in the J_n for e, i -> 0. J4 and J6 are 3% of it.
    """
    a, x = 1.0, 1.0 / 1.8
    j2, j4, j6 = JUPITER.values()
    n = math.sqrt(1 + 1.5 * j2 * x ** 2 - 15 / 8 * j4 * x ** 4 + 35 / 16 * j6 * x ** 6)
    kappa = math.sqrt(1 - 1.5 * j2 * x ** 2 + 45 / 8 * j4 * x ** 4 - 175 / 16 * j6 * x ** 6)
    nu = math.sqrt(1 + 4.5 * j2 * x ** 2 - 75 / 8 * j4 * x ** 4 + 245 / 16 * j6 * x ** 6)
    # Same angular momentum as the circular orbit of radius a, small radial and vertical displacements.
    small = 1e-4
    v_init = np.zeros(12)
    v_init[6:9] = (a * (1 - small), 0.0, small)
    v_init[10] = n * a / (1 - small)
    masses = [1.0, 1e-15]
    oblateness = {0: {**JUPITER, "radius": x}}
    p = append_zonal_params([1.0, *masses], oblateness)
    solver = TidesSolver(mincseries_func=make_zonal_mincseries(2, oblateness), nvar=12, npar=len(p),
                         tolrel=1e-15, tolabs=1e-15, maxord=30, minord=8)
    t_hist, states = solver.solve(v_init, p, tini=0.0, tend=600.0, dt=0.25)
    r, v = states[:, 6:9] - states[:, 0:3], states[:, 9:12] - states[:, 3:6]
    rho = np.hypot(r[:, 0], r[:, 1])
    v_rho = (r[:, 0] * v[:, 0] + r[:, 1] * v[:, 1]) / rho

    def rate(angle):
        return np.polyfit(t_hist, np.unwrap(angle), 1)[0]

    longitude = rate(np.arctan2(r[:, 1], r[:, 0]))
    apsidal = longitude - rate(np.arctan2(v_rho / kappa, a - rho))
    nodal = longitude - rate(np.arctan2(-v[:, 2] / nu, r[:, 2]))
    print(f"Jupiter: apsidal ratio {apsidal / (n - kappa):.6f}, nodal ratio {nodal / (n - nu):.6f}")
    assert abs(apsidal / (n - kappa) - 1.0) < 1e-4
    assert abs(nodal / (n - nu) - 1.0) < 1e-4


@pytest.mark.parametrize("options", [{"coordinates": "jacobi"},
                                     pytest.param({"precision": "dd"}, marks=pytest.mark.skipif(
                                         not HAS_GMPY2, reason="requires gmpy2")),
                                     "close approach", "variational"])
def test_higher_harmonics_through_every_entry_point(options):
    key, masses, c = "star_planet_moon", [1.0, 1e-3, 1e-6], 1e3
    elements = {0: None, 1: {"a": 1.0, "e": 0.1, "i": 0.1, "lan": 0.2, "aop": 0.3, "ta": 0.4},
                2: {"a": 5e-3, "e": 0.1, "i": 0.3, "lan": 0.1, "aop": 0.2, "ta": 0.3}}
    oblateness = {1: {**JUPITER, "J3": 1e-4, "radius": 1e-3, "i": 0.4}, 0: {"J2": 1e-4, "radius": 5e-3}}
    physics = dict(physics="eih", speed_of_light=c)
    run = dict(elements=elements, tend=0.2, dt=0.1, tolrel=1e-14, tolabs=1e-14, maxord=28, **physics)
    _, reference, p, _ = HierarchicalSystemTemplates.solve_nbody(key, masses, oblateness=oblateness, **run)
    assert len(p) == 1 + 3 + 1 + 5 + 8
    _, j2_only, _, _ = HierarchicalSystemTemplates.solve_nbody(
        key, masses, oblateness={0: oblateness[0], 1: {"J2": JUPITER["J2"], "radius": 1e-3, "i": 0.4}}, **run)
    if options == "close approach":
        system = HierarchicalSystemTemplates.build(key, masses, elements)
        state, _, nodes = system.generate()
        integrator = CloseApproachIntegrator.from_system(system, nodes, oblateness=oblateness, tolrel=1e-14,
                                                         tolabs=1e-14, e_enter=0.05, e_leave=0.01, **physics)
        states = integrator.integrate(state, 0.0, 0.2, 0.1)[1]
        assert integrator.switches
    elif options == "variational":
        system, y0, p = VariationalSystem.from_template(key, masses, elements=elements, oblateness=oblateness, **physics)
        states = system.integrate(y0, p, 0.0, 0.2, 0.1, tolrel=1e-14, tolabs=1e-14).states
    else:
        if "precision" in options:
            run.update(tolrel=1e-25, tolabs=1e-25, maxord=50)
        states = HierarchicalSystemTemplates.solve_nbody(key, masses, oblateness=oblateness, **run, **options)[1]
    assert np.max(np.abs(np.asarray(states, dtype=float) - reference)) < 1e-10
    assert np.max(np.abs(j2_only - reference)) > 1e-8


def test_averaged_models_reject_higher_harmonics():
    oblateness = {0: {"J2": 1e-3, "J4": -1e-5, "radius": 0.01}}
    with pytest.raises(ValueError, match="only include J2"):
        SecularTriple(oblate=oblateness)
    with pytest.raises(ValueError, match="only include J2"):
        SecularTriple.params([1.0, 0.1, 0.1], 1.0, 10.0, oblateness=oblateness)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
