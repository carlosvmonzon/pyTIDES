"""
tests/integrators/test_doubledouble.py

Double-double precision (``TidesSolver(precision="dd")``, ``solve_dd`` and
``precision="dd"`` in the template API; exotides/integrators/doubledouble.py):

1. The arithmetic primitives against 200-bit gmpy2 values: errors at the
   level of 2**-106 ~ 1.2e-32.
2. A Kepler orbit (e = 0.5) returns to its initial state after ten periods
   to ~1e-29.
3. A star-planet-moon system agrees with ``TidesSolver`` in 128-bit mpfr
   (same tolerance, same steps) to ~1e-28, far beyond float64, with either
   order rule and step controller; the hand-written generators work through
   their traced equivalents.
4. Integrating back to the start recovers the initial state; invalid input
   raises.
5. Events: contact times against Kepler's equation and against mpfr to
   ~1e-28, a grazing contact, and non-terminal events with a direction.
6. The template API: the same problem as ``precision="mpfr"`` from the same
   elements and decimal output steps, with every physics and coordinates;
   initial conditions and spin axes beyond float64; tolerances that suit the
   arithmetic by default; the caller's gmpy2 context left alone.
7. Closed-form solutions of a system that uses every operation, an
   equilibrium, variables without error control, and refused operations.
8. A head-on collision raises, in "dd" and in float64.
"""

import math
import warnings

import numpy as np
import pytest

from exotides.core import HAS_GMPY2, TidesSolver, gmpy2, vector_error_groups
from exotides.events import Event, collision_event
from exotides.integrators import doubledouble as dd
from exotides.hierarchy import HierarchicalSystemTemplates
from exotides.forces import linear_drag, make_nbody_mincseries
from exotides.generic import make_mincseries
from exotides.jacobi import JacobiTransform, make_jacobi_mincseries
from exotides.nbody import compute_energy, nbody_mincseries, nbody_pn_mincseries
from exotides.relativity import eih_mincseries

pytestmark = [
    pytest.mark.skipif(not HAS_GMPY2, reason="gmpy2 is not installed"),
    pytest.mark.skipif(not dd.HAS_NUMBA, reason="Numba is not installed"),
]


@pytest.fixture
def precision():
    context = gmpy2.get_context()
    old = context.precision
    context.precision = 200
    yield
    context.precision = old


def value(pair):
    return gmpy2.mpfr(pair[0]) + gmpy2.mpfr(pair[1])


def largest(difference):
    return max(abs(float(x)) for x in np.ravel(difference))


def dd_solver(series, nvar, npar, **options):
    return TidesSolver(series, nvar, npar, **{**dict(tolrel=1e-30, tolabs=1e-30, maxord=60, precision="dd"), **options})


def test_primitives(precision):
    mp = gmpy2.mpfr
    a = dd.dd_div(1.0, 0.0, 3.0, 0.0)
    b = dd.dd_sqrt(2.0, 0.0)
    c = dd.dd_mul(*a, *b)
    d = dd.dd_add(*c, *dd.dd_div_d(*a, 7.0))
    exact_a, exact_b = mp(1) / 3, gmpy2.sqrt(mp(2))
    exact_d = exact_a * exact_b + exact_a / 7
    for pair, exact in [(a, exact_a), (b, exact_b), (c, exact_a * exact_b), (d, exact_d)]:
        assert abs(float((value(pair) - exact) / exact)) < 4e-32
    p, e = dd.two_prod(0.1, 0.7)
    assert mp(p) + mp(e) == mp(0.1) * mp(0.7)
    # to_dd keeps 106 bits of an mpfr value.
    assert abs(float(value(dd.to_dd(exact_b)) - exact_b)) < 2e-32
    # Floats are read as decimals.
    assert abs(float(value(dd.to_dd(0.1)) - mp(1) / 10)) < 1e-33


def kepler_state(e=0.5, m0=1.0, m1=0.5):
    M = m0 + m1
    r = 1.0 + e
    v = math.sqrt(M * (1.0 - e) / (1.0 + e))
    rel = np.array([r, 0.0, 0.0, 0.0, v, 0.0])
    return np.concatenate([-m1 / M * rel, m0 / M * rel]), [m0, m1]


def test_kepler_orbit_closes(precision):
    y0, masses = kepler_state()
    ym = [gmpy2.mpfr(float(x)) for x in y0]
    # Period of the float64 initial state itself, from its energy.
    rel = [ym[6 + c] - ym[c] for c in range(6)]
    M = gmpy2.mpfr(sum(masses))
    a = 1 / (2 / gmpy2.sqrt(sum(x * x for x in rel[:3])) - sum(x * x for x in rel[3:]) / M)
    period = 2 * gmpy2.const_pi() * gmpy2.sqrt(a ** 3 / M)

    solver = dd_solver(nbody_mincseries, 12, 3)
    t, states = solver.solve(ym, [1.0, *masses], 0.0, 10 * period, period)
    print(f"Kepler: {solver.last_run_stats}")
    assert len(t) == 11 and isinstance(t[0], gmpy2.mpfr) and isinstance(states[0, 0], gmpy2.mpfr)
    errors = largest(states - np.array(ym, dtype=object))
    print(f"max error after whole periods: {errors:.2e}")
    assert errors < 1e-28


@pytest.mark.parametrize("options", [{}, {"order_rule": "tides", "stepsize_controller": "pytides"},
                                     {"error_groups": vector_error_groups(18)}])
def test_matches_mpfr_solver(precision, options):
    v, p, _ = HierarchicalSystemTemplates.initial_conditions("star_planet_moon", [1.0, 1e-3, 1e-5])
    gmpy2.get_context().precision = 128
    runs = {}
    for name in ("dd", "mpfr"):
        solver = dd_solver(nbody_mincseries, 18, 4, precision=name, **options)
        _, states = solver.solve(v, p, 0.0, 2.0, 0.5)
        runs[name] = states, solver.last_run_stats
    assert runs["dd"][1] == runs["mpfr"][1]
    difference = largest(runs["dd"][0] - runs["mpfr"][0])
    print(f"double-double vs 128-bit mpfr {options}: {difference:.2e}")
    assert difference < 1e-27


def test_hand_written_generators_through_their_traces():
    masses = [1.0, 1e-3, 1e-5]
    v, p, _ = HierarchicalSystemTemplates.initial_conditions("star_planet_moon", masses)
    with_c = [*p, 30.0]
    for series, params, relativity in ((nbody_pn_mincseries, with_c, "pn"), (eih_mincseries, with_c, "eih")):
        _, states = dd.solve_dd(series, v, params, tend=0.5, dt=0.5)
        _, traced = dd.solve_dd(make_nbody_mincseries(3, relativity=relativity), v, params, tend=0.5, dt=0.5)
        assert largest(states - traced) < 1e-28
    transform = JacobiTransform.from_tree(masses, (0, (1, 2)))
    _, states = dd.solve_dd(make_jacobi_mincseries(transform), transform.to_jacobi(v), p, tend=0.5, dt=0.5)
    double = TidesSolver(nbody_mincseries, 18, 4, tolrel=1e-15, tolabs=1e-15).solve(v, p, 0.0, 0.5, 0.5)[1]
    assert largest(transform.to_barycentric(states.astype(np.float64)) - double) < 1e-12


def test_backward_and_errors(precision):
    y0, masses = kepler_state(e=0.3)
    p = [1.0, *masses]
    _, forward = dd.solve_dd(nbody_mincseries, y0, p, 0.0, 7.5, 2.5)
    t, back = dd.solve_dd(nbody_mincseries, forward[-1], p, 7.5, 0.0, -2.5)
    assert largest(back[-1] - forward[0]) < 1e-28 and t[-1] == 0

    with pytest.raises(ValueError, match="components"):
        dd_solver(nbody_mincseries, 12, 3).solve(y0[:6], p, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="parameters"):
        dd_solver(nbody_mincseries, 12, 3).solve(y0, p[:2], 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="contradicts"):
        dd_solver(nbody_mincseries, 12, 3, is_mpfr=True)
    with pytest.raises(ValueError, match="precision must be"):
        dd_solver(nbody_mincseries, 12, 3, precision="quad")
    with pytest.raises(ValueError, match="defect_error_control"):
        dd_solver(nbody_mincseries, 12, 3, defect_error_control=True).solve(y0, p, 0.0, 1.0, 1.0)


@pytest.mark.parametrize("depth", ["0.1", "1e-9"])
def test_collision_time_beyond_float64(precision, depth):
    """Test particle on an e = 1/2 orbit from apocentre: the contact time follows from Kepler's equation."""
    mp = gmpy2.mpfr
    y = [mp(0)] * 6 + [mp("1.5"), mp(0), mp(0), mp(0), 1 / gmpy2.sqrt(mp(3)), mp(0)]
    radius = float(mp("0.5") / (1 - mp(depth)))
    E = gmpy2.acos((1 - mp(radius)) * 2)
    contact = gmpy2.const_pi() - (E - gmpy2.sin(E) / 2)
    times = {}
    for name in ("dd", "mpfr"):
        solver = dd_solver(nbody_mincseries, 12, 3, precision=name)
        t, states = solver.solve(y, [1.0, 1.0, 0.0], 0.0, 5.0, 1.0, events=[collision_event(0, 1, radius, 0.0)])
        assert len(solver.last_events) == 1 and solver.last_events[0]["time"] == t[-1]
        assert np.array_equal(solver.last_events[0]["state"], states[-1])
        times[name] = t[-1]
        # At a grazing contact dr/dt -> 0 and the time is worse determined.
        assert abs(float(t[-1] - contact)) < 1e-28 / math.sqrt(float(depth))
    assert abs(float(times["dd"] - times["mpfr"])) < 1e-28 / math.sqrt(float(depth))


def test_non_terminal_events(precision):
    """Zeros of cos t."""
    series = make_mincseries(lambda t, y, p: [y[1], -y[0]], 2)
    events = [Event(lambda t, y: y[0], terminal=False, direction=d, name=str(d)) for d in (0, 1, -1)]
    solver = dd_solver(series, 2, 0, error_groups=[[0, 1]])
    t, _ = solver.solve([1, 0], [], 0.0, 10.0, 10.0, events=events)
    assert t[-1] == 10
    half_pi = gmpy2.const_pi() / 2
    for direction, multiples in ((0, (1, 3, 5)), (1, (3,)), (-1, (1, 5))):
        times = [hit["time"] for hit in solver.last_events if hit["name"] == str(direction)]
        assert len(times) == len(multiples)
        assert largest([time - k * half_pi for time, k in zip(times, multiples)]) < 1e-29


TEMPLATE = ("star_planet_moon", [1.0, 1e-3, 1e-6])


def test_template_dd_matches_mpfr(precision):
    solve = HierarchicalSystemTemplates.solve_hierarchy
    gmpy2.get_context().precision = 128
    span = dict(tend=1.0, dt=0.1)      # not exact in binary
    t, states, p, nodes = solve(*TEMPLATE, precision="dd", **span)
    t_ref, reference, p_ref, _ = solve(*TEMPLATE, precision="mpfr", tolrel=1e-30, tolabs=1e-30, maxord=60, **span)
    assert t.shape == t_ref.shape == (11,) and states.shape == reference.shape == (11, 18)
    assert largest(t - t_ref) < 1e-31
    assert list(p) == list(p_ref) and p[2] == gmpy2.mpfr("0.001")
    assert [node.name for node in nodes] == ["Star", "Planet", "Moon"]
    # Both start from the elements at full precision, not from float64 states.
    assert largest(states[0] - reference[0]) < 1e-31
    rounded = HierarchicalSystemTemplates.initial_conditions(*TEMPLATE)[0]
    assert 1e-19 < largest(states[0] - rounded) < 1e-15
    difference = largest(states - reference)
    print(f"template, dd vs mpfr: {difference:.2e}")
    assert difference < 1e-27

    energy = compute_energy(states, p[1:], p[0])
    assert largest(energy / energy[0] - 1) < 1e-28


def test_template_dd_against_double():
    before = gmpy2.get_context().precision
    options = dict(tend=5.0, dt=1.0)
    _, states, _, _ = HierarchicalSystemTemplates.solve_nbody(*TEMPLATE, precision="dd", **options)
    assert gmpy2.get_context().precision == before
    _, default, _, _ = HierarchicalSystemTemplates.solve_nbody(*TEMPLATE, **options)
    _, double, _, _ = HierarchicalSystemTemplates.solve_nbody(*TEMPLATE, precision="double", **options)
    assert default.dtype == np.float64 and np.array_equal(default, double)
    assert largest(states.astype(np.float64) - double) < 1e-8
    # An explicit tolerance is honoured.
    _, loose, _, _ = HierarchicalSystemTemplates.solve_nbody(*TEMPLATE, precision="dd", tolrel=1e-12, tolabs=1e-12,
                                                             **options)
    assert 1e-15 < largest(loose - states) < 1e-8


def test_template_dd_single_body():
    t, states, _, _ = HierarchicalSystemTemplates.solve_nbody("single_star", [1.0], precision="dd", tend=1.0, dt=0.5)
    assert len(t) == 3 and largest(states) == 0.0


PHYSICS = {
    "j2": dict(oblateness={0: {"J2": 1e-3, "radius": 0.01, "i": 0.3, "lan": 0.7},
                           1: {"J2": 0.02, "radius": 1e-3, "axis": [0.1, 0.2, 0.9]}}),
    "pn": dict(physics="pn", speed_of_light=30.1),
    "all": dict(physics="eih", speed_of_light=30.1, oblateness={0: {"J2": 1e-3, "radius": 0.01, "i": 0.3}},
                forces=[linear_drag(1, 0, 0.01)], coordinates="jacobi"),
}


@pytest.mark.parametrize("name", PHYSICS)
def test_template_dd_with_other_physics_matches_mpfr(precision, name):
    gmpy2.get_context().precision = 128
    solve = HierarchicalSystemTemplates.solve_nbody
    system = ("star_two_planets", [1.0, 1e-3, 3e-3])
    span = dict(tend=0.4, dt=0.2)
    t, states, p, _ = solve(*system, precision="dd", **span, **PHYSICS[name])
    _, reference, p_ref, _ = solve(*system, precision="mpfr", tolrel=1e-30, tolabs=1e-30, maxord=60, **span,
                                   **PHYSICS[name])
    difference = largest(states - reference)
    print(f"{name}: dd vs mpfr {difference:.2e}")
    assert len(t) == 3 and list(p) == list(p_ref)
    assert difference < 1e-28
    # The extra terms are there.
    _, newtonian, _, _ = solve(*system, precision="dd", **span)
    assert largest(states - newtonian) > 1e-9


def test_spin_axis_beyond_float64(precision):
    axis = {0: {"J2": 1e-3, "radius": 0.01, "i": 0.3, "lan": 0.7}}
    for spec in (axis, {0: {"J2": 1e-3, "radius": 0.01, "axis": [0.1, 0.2, 0.9]}}):
        _, _, p, _ = HierarchicalSystemTemplates.solve_nbody("star_planet", [1.0, 1e-3], precision="dd",
                                                             oblateness=spec, tend=0.1, dt=0.1)
        assert abs(float(sum(k * k for k in p[-3:]) - 1)) < 1e-35


def test_generic_system_against_closed_forms(precision):
    """Time dependence, divisions, half-integer and negative powers, decimal constants, sparse series."""
    def rhs(t, y, p):
        return [
            -2 * t * y[0] * y[0],             # 1 / (1 + t^2)
            0.1,                              # t / 10
            -4 * t ** 3 * y[2] ** 2,          # 1 / (1 + t^4): only every fourth coefficient
            p[0] * y[3] ** -2.5,              # (1 + 7/2 p t)^(2/7)
            1 / (2 * (1 + t) ** 0.5),         # sqrt(1 + t)
            y[5] / (1 + t) * 3,               # (1 + t)^3
            (2 + t) ** -3,                    # 1/8 - 1 / (2 (2 + t)^2)
        ]

    t, states = dd.solve_dd(make_mincseries(rhs, 7, 1), [1, 0, 1, 1, 1, 1, 0], [0.3], 0.0, 1.2, 0.4)
    mp = gmpy2.mpfr
    for k in range(4):
        s = mp(2 * k) / 5
        exact = [1 / (1 + s ** 2), s / 10, 1 / (1 + s ** 4), (1 + mp(21) / 20 * s) ** (mp(2) / 7),
                 gmpy2.sqrt(1 + s), (1 + s) ** 3, mp(1) / 8 - 1 / (2 * (2 + s) ** 2)]
        assert abs(float(t[k] - s)) < 1e-31
        assert largest(states[k] - np.array(exact, dtype=object)) < 1e-29


def test_equilibrium_and_ungrouped_variables():
    with pytest.warns(RuntimeWarning, match="equilibrium"):
        t, still = dd.solve_dd(make_mincseries(lambda t, y, p: [y[1], -y[0]], 2), [0, 0], tend=1.0, dt=0.25)
    assert largest(still) == 0.0 and np.array_equal(t.astype(float), np.arange(5) / 4)
    series = make_mincseries(lambda t, y, p: [y[1], -y[0], 1e6 * y[0]], 3)
    _, grouped = dd.solve_dd(series, [1, 0, 0], tend=1.0, dt=1.0, error_groups=[[0, 1]])
    assert abs(float(grouped[-1, 0]) - math.cos(1.0)) < 1e-15
    assert abs(float(grouped[-1, 2]) - 1e6 * math.sin(1.0)) < 1e-9


def test_solve_dd_refuses():
    import exotides.generic.tracing as tr
    for rhs, text in ((lambda t, y, p: [tr.sin(y[0])], "cos, sin"), (lambda t, y, p: [tr.exp(y[0])], "exp"),
                      (lambda t, y, p: [y[0] ** 0.3], "0.3")):
        with pytest.raises(ValueError, match=text):
            dd.solve_dd(make_mincseries(rhs, 1), [1.0])
    with pytest.raises(TypeError, match="traced"):
        dd.solve_dd(lambda t, v, p, XVAR, ORDER, MO: None, [1.0])
    series = make_mincseries(lambda t, y, p: [y[1], -p[0] * y[0]], 2, 1)
    with pytest.raises(ValueError, match="2 variables and 1 parameters"):
        dd.solve_dd(series, [1.0], [1.0])
    with pytest.raises(FloatingPointError, match="division by zero"):
        dd.solve_dd(make_mincseries(lambda t, y, p: [1 / (t - 1)], 1), [0.0], tini=1.0, tend=2.0, dt=1.0)


def test_template_dd_options():
    solve = HierarchicalSystemTemplates.solve_nbody
    for option in ({"use_numba": False}, {"defect_error_control": True}):
        with pytest.raises(ValueError, match=next(iter(option))):
            solve(*TEMPLATE, precision="dd", **option)
    options = dict(precision="dd", tend=0.35, dt=0.1)      # tend off the output grid
    t, states, _, _ = solve(*TEMPLATE, use_numba=True, **options)
    assert len(t) == 5 and abs(float(t[-1]) - 0.35) < 1e-16
    _, tides, _, _ = solve(*TEMPLATE, order_rule="tides", stepsize_controller="pytides", **options)
    assert 0.0 < largest(states - tides) < 1e-27


def test_template_precision_argument(precision):
    solve = HierarchicalSystemTemplates.solve_hierarchy
    with pytest.raises(ValueError, match="precision must be"):
        solve(*TEMPLATE, precision="quad")
    for name, flag in (("dd", True), ("double", True), ("mpfr", False)):
        with pytest.raises(ValueError, match="contradicts"):
            solve(*TEMPLATE, precision=name, is_mpfr=flag)
    options = dict(physics="eih", speed_of_light=1e4, oblateness={0: {"J2": 1e-3, "radius": 1e-3}},
                   coordinates="jacobi", tend=0.2, dt=0.1)
    _, states, _, _ = solve(*TEMPLATE, precision="mpfr", **options)
    _, double, _, _ = solve(*TEMPLATE, **options)
    assert isinstance(states[-1, 0], gmpy2.mpfr) and states[-1, 0].precision == 200
    assert largest(states.astype(np.float64) - double) < 1e-9


def test_collision_raises():
    y0 = [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
    p = [1.0, 0.5, 0.5]
    fall = math.pi / math.sqrt(8.0)
    for name in ("dd", "double"):
        solver = dd_solver(nbody_mincseries, 12, 3, precision=name, tolrel=1e-16, tolabs=1e-16)
        solver.solve(y0, p, 0.0, 1.0, 1.0)
        # The error alone, without warnings of numpy.
        with warnings.catch_warnings(), pytest.raises(FloatingPointError, match="no longer finite") as error:
            warnings.simplefilter("error")
            solver.solve(y0, p, 0.0, 2.0, 2.0)
        # The time reported is the start of the last step, next to the collision.
        assert abs(fall - float(str(error.value).split("t = ")[1].split(":")[0])) < 1e-6
    with pytest.raises(FloatingPointError, match="division by zero"):
        dd_solver(nbody_mincseries, 12, 3).solve([0.0] * 12, p, 0.0, 1.0, 1.0)
