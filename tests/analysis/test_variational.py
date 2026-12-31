"""
tests/analysis/test_variational.py

Variational equations and chaos indicators (exotides/analysis/variational.py):

1. The automatically differentiated tangent dynamics J delta of the N-body
   equations (EIH with an oblate body and a user force) against central
   finite differences of the right-hand side.
2. A linear system with known solution, delta(t) = e^(a t) R(b t) delta0:
   tangent vectors and ln|delta| = a t exactly (largest exponent a).
3. MEGNO: 0 for the (isochronous) harmonic oscillator, -> 2 for a Kepler
   orbit and a regular Henon-Heiles orbit, ~lambda t / 2 for a chaotic one,
   whose largest exponent is ~0.1 (and the FLI tells the two apart too).
4. Lorenz Lyapunov spectrum with three tangent vectors: the sum equals the
   trace of the Jacobian, -(sigma + 1 + beta), to round-off; lambda_1 ~ 0.906
   and lambda_2 ~ 0.
5. A stable star-planet-moon system through VariationalSystem.nbody has
   <Y> close to 2.
6. The differentiation rules of every operation (exotides/analysis/_autodiff.py)
   against central differences, with one derivative and with several.
7. VariationalSystem.from_template builds the problem of solve_nbody.
8. High precision ("dd", "mpfr"): the exact solution of 2 to 1e-28, also with
   two vectors; the orbit of solve_nbody; results that do not depend on the
   renormalisations; and the tangent vectors of an N-body problem against
   differences of neighbouring orbits.
9. Backwards in time: the indicators of the reversed equations, the exponents
   of a linear system with the signs changed, and the return to the start.
"""

import math

import numpy as np
import pytest

from exotides.core import HAS_GMPY2, gmpy2
from exotides.forces import Force, append_force_params, linear_drag, make_nbody_mincseries
from exotides.hierarchy import HierarchicalSystemTemplates
from exotides.zonal import append_zonal_params
from exotides.relativity import append_pn_params
from exotides.generic.tracing import cos, exp, log, sin, sqrt, tan
from exotides.analysis._autodiff import gradient
from exotides.analysis.variational import VariationalSystem

TOL = dict(tolrel=1e-14, tolabs=1e-14)


def oscillator(t, y, p):
    return [y[1], -y[0]]


def kepler(t, y, p):
    x, yy, vx, vy = y
    r3 = (x * x + yy * yy) ** -1.5
    return [vx, vy, -x * r3, -yy * r3]


def henon_heiles(t, y, p):
    x, yy, px, py = y
    return [px, py, -x - 2.0 * x * yy, -yy - x * x + yy * yy]


def henon_heiles_ic(energy, y, py=0.0):
    """x = 0 and px > 0 from the energy."""
    return [0.0, y, math.sqrt(2.0 * energy - py * py - y * y + 2.0 * y ** 3 / 3.0), py]


def lorenz(t, y, p):
    sigma, rho, beta = p
    x, yy, z = y
    return [sigma * (yy - x), x * (rho - z) - yy, x * yy - beta * z]


def harmonic_field(t, pos, vel, mu, q):
    return [[-q[0] * pos[i][c] for c in range(3)] for i in range(len(pos))]


def test_tangent_dynamics_match_finite_differences():
    key, masses = "star_planet_moon", [1.0, 1e-3, 1e-5]
    v, p, _ = HierarchicalSystemTemplates.initial_conditions(key, masses)
    oblateness = {1: {"J2": 1e-2, "radius": 1e-3, "i": 0.3, "lan": 0.1}}
    force = Force(harmonic_field, params=[1e-3])
    p = append_force_params(append_zonal_params(append_pn_params(p, 1e3), oblateness, n_bodies=3), [force])

    plain = make_nbody_mincseries(3, relativity="eih", oblate=[1], forces=[force])
    vs = VariationalSystem.nbody(3, relativity="eih", oblate=[1], forces=[force])
    rng = np.random.default_rng(3)
    delta = rng.normal(size=18)

    def first_order(generator, state, params, n_columns):
        XVAR = np.zeros((3, n_columns + 1))
        generator(0.0, state, params, XVAR, 1, 2)
        return XVAR[1, 1:]

    tangent = first_order(vs.mincseries, np.concatenate([v, delta, [0.0]]), np.append(p, 0.0), vs.n_total)[18:36]
    # Separations are ~1e-2 (moon) to 1, so a step of 1e-7 keeps the
    # truncation error of the differences below ~1e-9 relative.
    h = 1e-7
    fd = (first_order(plain, v + h * delta, p, 18) - first_order(plain, v - h * delta, p, 18)) / (2.0 * h)
    error = np.max(np.abs(tangent - fd)) / np.max(np.abs(fd))
    print(f"J delta vs central differences: relative difference {error:.2e}")
    assert error < 1e-6


def test_linear_system_exact_solution():
    a, b = 0.05, 1.3

    def spiral(t, y, p):
        return [a * y[0] + b * y[1], -b * y[0] + a * y[1]]

    result = VariationalSystem(spiral, 2).integrate([1.0, 0.0], [], 0.0, 40.0, 2.0, deltas=[[0.6, 0.8]],
                                                    renormalize_every=10.0, **TOL)
    assert np.max(np.abs(result.log_norms[:, 0] - a * result.t)) < 1e-12
    assert abs(result.mlce[-1] - a) < 1e-13
    angle = -b * result.t
    expected = np.stack([0.6 * np.cos(angle) - 0.8 * np.sin(angle), 0.6 * np.sin(angle) + 0.8 * np.cos(angle)], axis=1)
    # The tangent vector keeps the exact direction (its size is reset at
    # every renormalisation).
    direction = result.tangents[:, 0, :] / np.linalg.norm(result.tangents[:, 0, :], axis=1)[:, None]
    assert np.max(np.abs(direction - expected)) < 1e-12


def test_megno_regular_and_chaotic():
    osc = VariationalSystem(oscillator, 2).integrate([1.0, 0.0], [], 0.0, 100.0, 0.5, **TOL)
    assert abs(osc.mean_megno[-1]) < 1e-12 and abs(osc.mlce[-1]) < 1e-12

    kep = VariationalSystem(kepler, 4).integrate([1.0, 0.0, 0.0, 1.2], [], 0.0, 2000.0, 1.0, **TOL)
    print(f"Kepler: <Y> = {kep.mean_megno[-1]:.3f}")
    assert abs(kep.mean_megno[-1] - 2.0) < 0.1

    hh = VariationalSystem(henon_heiles, 4)
    regular = hh.integrate(henon_heiles_ic(1.0 / 12.0, 0.0), [], 0.0, 2000.0, 0.5, **TOL)
    chaotic = hh.integrate(henon_heiles_ic(1.0 / 6.0, 0.0), [], 0.0, 2000.0, 0.5, **TOL)
    print(f"Henon-Heiles regular: <Y> = {regular.mean_megno[-1]:.3f}, FLI = {regular.fli[-1]:.1f}")
    print(f"Henon-Heiles chaotic: <Y> = {chaotic.mean_megno[-1]:.1f}, lambda = {chaotic.mlce[-1]:.4f}, "
          f"FLI = {chaotic.fli[-1]:.1f}")
    assert abs(regular.mean_megno[-1] - 2.0) < 0.1
    assert 0.07 < chaotic.mlce[-1] < 0.15
    # Chaotic MEGNO grows like lambda t / 2.
    assert chaotic.mean_megno[-1] > 0.3 * chaotic.mlce[-1] * 2000.0
    assert chaotic.fli[-1] > 10.0 * regular.fli[-1]


def test_lorenz_lyapunov_spectrum():
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    result = VariationalSystem(lorenz, 3, npar=3, n_tangent=3).integrate(
        [1.0, 1.0, 20.0], [sigma, rho, beta], 0.0, 500.0, 0.05, renormalize_every=0.5,
        tolrel=1e-12, tolabs=1e-12)
    spectrum = result.lyapunov_spectrum
    print(f"Lorenz spectrum: {spectrum}, sum {spectrum.sum():.12f}")
    # Phase-space volume contracts at the constant rate div f = -(sigma + 1 + beta).
    assert abs(spectrum.sum() + sigma + 1.0 + beta) < 1e-8
    assert abs(spectrum[0] - 0.906) < 0.03
    assert abs(spectrum[1]) < 0.02


def test_nbody_megno_stable_system():
    masses = [1.0, 1e-3, 1e-5]
    v, p, _ = HierarchicalSystemTemplates.initial_conditions("star_planet_moon", masses)
    result = VariationalSystem.nbody(3).integrate(v, p, 0.0, 200.0, 0.5, tolrel=1e-13, tolabs=1e-13)
    print(f"star-planet-moon: <Y> = {result.mean_megno[-1]:.3f}, lambda = {result.mlce[-1]:.2e}")
    assert abs(result.mean_megno[-1] - 2.0) < 0.3


def every_operation(y):
    a, b, c = y
    terms = [a + 2.0, 2.0 + a, a - b, 3.0 - b, 2 - b, a * b, 1.5 * c, a / b, 2.0 / b, a / 4.0, -c, +c,
             a ** 0, a ** 1, a ** 3, b ** 0.5, b ** -1.5, b ** -2, b ** a, 2.0 ** c, exp(a), log(b), sin(c), cos(a),
             tan(a), sqrt(b), np.sin(a), a * 0.0, c * c]
    total = 0.0
    for weight, term in enumerate(terms, start=1):
        total = total + weight * term
    return total


def test_differentiation_rules():
    y = [0.7, 1.9, -0.4]
    computed = gradient(every_operation, y)
    h = 1e-3
    for k in range(3):
        def shifted(steps, k=k):
            return every_operation([x + steps * h * (n == k) for n, x in enumerate(y)])
        # Central differences of sixth order.
        expected = (45 * (shifted(1) - shifted(-1)) - 9 * (shifted(2) - shifted(-2)) + shifted(3) - shifted(-3)) / (60 * h)
        assert abs(computed[k] - expected) < 1e-9 * abs(expected)
    assert gradient(lambda z: 3.0, y) == [0.0, 0.0, 0.0]
    assert gradient(lambda z: z[1] ** 2, [0.0, 0.0]) == [0.0, 0.0]
    with pytest.raises(TypeError, match="needs the value"):
        gradient(lambda z: z[0] if z[0] > 0 else z[1], y)


def test_from_template_is_the_problem_of_solve_nbody():
    masses, c = [1.0, 1e-3, 1e-5], 1e3
    options = dict(physics="eih", speed_of_light=c, forces=[linear_drag(1, 0, 1e-3)],
                   oblateness={1: {"J2": 1e-2, "radius": 1e-3, "i": 0.3}})
    system, y0, p = VariationalSystem.from_template("star_planet_moon", masses, **options)
    result = system.integrate(y0, p, 0.0, 2.0, 0.5, **TOL)
    _, states, p_nbody, _ = HierarchicalSystemTemplates.solve_nbody(
        "star_planet_moon", masses, tend=2.0, dt=0.5, **TOL, **options)
    assert np.array_equal(p, p_nbody)
    assert np.max(np.abs(result.states - states)) < 1e-11

    with pytest.warns(UserWarning, match="dominant mass"):
        VariationalSystem.from_template("binary_star", [1.0, 0.9], physics="pn", speed_of_light=c)
    with pytest.raises(ValueError, match="speed_of_light"):
        VariationalSystem.from_template("star_planet", [1.0, 1e-3], physics="eih")
    with pytest.raises(ValueError, match="relativity"):
        VariationalSystem.nbody(2, relativity="newton")


def test_several_tangent_vectors_in_one_pass():
    """Each tangent vector evolves as it does alone, and the function is evaluated once."""
    calls = []

    def rhs(t, y, p):
        calls.append(1)
        return kepler(t, y, p)

    deltas = np.linalg.qr(np.random.default_rng(1).normal(size=(4, 4)))[0]
    several = VariationalSystem(rhs, 4, n_tangent=3)
    assert len(calls) == 1
    y0, options = [1.0, 0.0, 0.0, 1.2], dict(renormalize_every=5.0, **TOL)
    together = several.integrate(y0, [], 0.0, 5.0, 0.5, deltas=deltas[:3], **options)
    for k in range(3):
        alone = VariationalSystem(kepler, 4).integrate(y0, [], 0.0, 5.0, 0.5, deltas=deltas[k], **options)
        assert np.max(np.abs(together.tangents[:, k] - alone.tangents[:, 0])) < 1e-11


needs_gmpy2 = pytest.mark.skipif(not HAS_GMPY2, reason="requires gmpy2")
MPFR = dict(precision="mpfr", tolrel=1e-32, tolabs=1e-32, maxord=60)


@pytest.fixture
def bits():
    """128-bit context for the comparisons, restored afterwards."""
    with gmpy2.context(gmpy2.get_context(), precision=128):
        yield


def largest(x):
    return max(abs(float(v)) for v in np.ravel(x))


@needs_gmpy2
@pytest.mark.parametrize("options", [dict(precision="dd"), MPFR])
def test_high_precision_exact_solution(bits, options):
    def spiral(t, y, p):
        return [p[0] * y[0] + p[1] * y[1], -p[1] * y[0] + p[0] * y[1]]

    # 0.05, 1.3, 0.6 and 0.8 are read as those decimals: |delta(0)| = 1 exactly.
    result = VariationalSystem(spiral, 2, npar=2, n_tangent=2).integrate(
        [1.0, 0.0], [0.05, 1.3], 0.0, 12.0, 0.4, deltas=[[0.6, 0.8], [0.6, -0.8]], renormalize_every=2.0, **options)
    rate = gmpy2.mpfr("0.05")
    assert largest(result.log_norms - rate * result.t[:, None]) < 1e-28
    assert largest(result.mlce[1:] - rate) < 1e-28 and largest(result.lyapunov_spectrum - rate) < 1e-28
    assert largest(result.t - [gmpy2.mpfr(k) * 2 / 5 for k in range(31)]) < 1e-30
    # u = delta.delta'/delta.delta = a, so A = a t^2/2, Y = a t and <Y> = a t/2.
    assert largest(result.megno[1:] - rate * result.t[1:]) < 1e-28
    assert largest(result.mean_megno[1:] - rate * result.t[1:] / 2) < 1e-28
    assert math.isnan(result.megno[0]) and math.isnan(result.mean_megno[0])
    angle = gmpy2.mpfr("1.3") * result.t[5]
    direction = result.tangents[5, 0] / gmpy2.exp(rate * result.t[5])
    expected = [gmpy2.mpfr(6) / 10 * gmpy2.cos(angle) + gmpy2.mpfr(8) / 10 * gmpy2.sin(angle),
                gmpy2.mpfr(8) / 10 * gmpy2.cos(angle) - gmpy2.mpfr(6) / 10 * gmpy2.sin(angle)]
    assert largest(direction - expected) < 1e-28


@needs_gmpy2
@pytest.mark.parametrize("precision", ["dd", "mpfr"])
def test_high_precision_template(bits, precision):
    # Two bodies in mpfr, which is much slower.
    key, masses = ("star_planet_moon", [1.0, 1e-3, 1e-5]) if precision == "dd" else ("star_planet", [1.0, 1e-3])
    options = dict(physics="eih", speed_of_light=1e3,
                   oblateness={1: {"J2": 0.01, "radius": 0.001, "axis": [0.1, 0.2, 0.9]}})
    control = dict(tolrel=1e-30, tolabs=1e-30, maxord=60)
    tend, dt = (1.0, 0.1) if precision == "dd" else (0.04, 0.01)
    system, y0, p = VariationalSystem.from_template(key, masses, precision=precision, **options)
    results = [system.integrate(y0, p, 0.0, tend, dt, renormalize_every=every, **control) for every in (2 * dt, tend)]
    _, states, p_nbody, _ = HierarchicalSystemTemplates.solve_nbody(
        key, masses, tend=tend, dt=dt, precision=precision, **control, **options)
    assert largest(p - p_nbody) == 0.0
    assert largest(results[0].states - states) < 1e-27
    for name in ("log_norms", "megno", "mean_megno"):
        a, b = (getattr(r, name)[1:] for r in results)
        assert isinstance(a.flat[0], gmpy2.mpfr) and largest(a - b) < 1e-26


@needs_gmpy2
def test_tangent_vectors_are_derivatives_of_the_solution(bits):
    system, y0, p = VariationalSystem.from_template("star_planet_moon", [1.0, 1e-3, 1e-5], precision="dd")
    delta = np.random.default_rng(7).normal(size=18)
    run = lambda y: system.integrate(y, p, 0.0, 1.0, 1.0, deltas=delta)      # noqa: E731
    centre = run(y0)
    h = gmpy2.mpfr("1e-12")
    difference = (run(y0 + h * centre.tangents[0, 0]).states[-1] - run(y0 - h * centre.tangents[0, 0]).states[-1]) / (2 * h)
    error = largest(difference - centre.tangents[-1, 0]) / largest(difference)
    print(f"tangent vector against differences of neighbouring orbits: {error:.1e}")
    assert error < 1e-15        # float64 could not do better than ~1e-10


@needs_gmpy2
def test_precision_is_chosen_and_kept():
    system = VariationalSystem(kepler, 4)
    y0 = [1.0, 0.0, 0.0, 1.2]
    before = gmpy2.get_context().precision
    double = system.integrate(y0, [], 0.0, 2.0, 0.5, **TOL)
    assert double.states.dtype == double.log_norms.dtype == np.float64
    dd = system.integrate(y0, [], 0.0, 2.0, 0.5, precision="dd")
    assert gmpy2.get_context().precision == before
    # At the precision of the results, not at that of the context.
    assert dd.mlce[-1].precision >= 106 and dd.t[1].precision >= 106
    assert largest(dd.states - double.states) < 1e-12 and largest(dd.megno[1:] - double.megno[1:]) < 1e-11
    # mpfr inputs are integrated in mpfr, as in TidesSolver.
    mpfr = system.integrate([gmpy2.mpfr(x) for x in y0], [], 0.0, 2.0, 0.5, **TOL)
    assert isinstance(mpfr.states[-1, 0], gmpy2.mpfr) and largest(mpfr.states - double.states) < 1e-12
    with pytest.raises(ValueError, match="precision must be"):
        system.integrate(y0, [], 0.0, 1.0, 1.0, precision="quad")
    with pytest.raises(ValueError, match="contradicts"):
        system.integrate(y0, [], 0.0, 1.0, 1.0, precision="dd", is_mpfr=True)


@pytest.mark.parametrize("precision", ["double", pytest.param("dd", marks=needs_gmpy2)])
def test_dependent_vectors_raise(precision):
    system = VariationalSystem(kepler, 4, n_tangent=2)
    for deltas in ([[1.0, 2.0, 0.0, 0.0], [2.0, 4.0, 0.0, 0.0]], [[0.0] * 4, [1.0, 0.0, 0.0, 0.0]]):
        with np.errstate(all="ignore"), pytest.raises(ValueError, match="linearly independent"):
            system.integrate([1.0, 0.0, 0.0, 1.2], [], 0.0, 1.0, 1.0, deltas=deltas, precision=precision)


@pytest.mark.parametrize("dt", [0.5, -0.5])
def test_backward_is_the_reversed_flow(dt):
    """The same as integrating dy/ds = -f(t0 - s, y) forwards, for a chaotic orbit and explicit time."""
    def forced(t, y, p):
        return [*henon_heiles(t, y, p)[:3], henon_heiles(t, y, p)[3] + 0.01 * cos(t)]

    def reversed_flow(s, y, p):
        return [-x for x in forced(3.0 - s, y, p)]

    y0 = henon_heiles_ic(1.0 / 6.0, 0.0)
    options = dict(deltas=np.eye(4)[:2], renormalize_every=5.0, **TOL)
    backward = VariationalSystem(forced, 4, n_tangent=2).integrate(y0, [], 3.0, -57.0, dt, **options)
    reference = VariationalSystem(reversed_flow, 4, n_tangent=2).integrate(y0, [], 0.0, 60.0, 0.5, **options)
    assert np.max(np.abs(backward.t - (3.0 - reference.t))) < 1e-12
    for name in ("states", "tangents", "log_norms", "megno", "mean_megno", "fli", "mlce", "lyapunov_spectrum"):
        a, b = np.asarray(getattr(backward, name)), np.asarray(getattr(reference, name))
        # The first value of the averages is undefined.
        assert np.nanmax(np.abs(a - b)) < 1e-8 * np.nanmax(np.abs(b)), name
        assert np.array_equal(np.isnan(a), np.isnan(b))


def test_backward_exponents_change_sign():
    system = VariationalSystem(lambda t, y, p: [0.3 * y[0], -0.1 * y[1]], 2, n_tangent=2)
    y0 = [1.0, 1.0]
    forward = system.integrate(y0, [], 0.0, 10.0, 0.5, deltas=[[1.0, 0.0], [0.0, 1.0]], **TOL)
    backward = system.integrate(forward.states[-1], [], 10.0, 0.0, 0.5, deltas=[[0.0, 1.0], [1.0, 0.0]], **TOL)
    assert np.max(np.abs(forward.lyapunov_spectrum - [0.3, -0.1])) < 1e-13
    assert np.max(np.abs(backward.lyapunov_spectrum - [0.1, -0.3])) < 1e-13
    assert backward.t[-1] == 0.0 and np.max(np.abs(backward.states[-1] - y0)) < 1e-13
    with pytest.raises(ValueError, match="whole number"):
        system.integrate(y0, [], 0.0, -1.0, 0.3)
    with pytest.raises(ValueError, match="whole number"):
        system.integrate(y0, [], 0.0, 0.0, 0.5)


@needs_gmpy2
def test_backward_in_double_double(bits):
    system, y0, p = VariationalSystem.from_template("star_planet_moon", [1.0, 1e-3, 1e-5], precision="dd")
    out = system.integrate(y0, p, 0.0, 1.0, 0.1, renormalize_every=0.3)
    # The tangent vector comes back to the initial one, with the opposite growth.
    back = system.integrate(out.states[-1], p, 1.0, 0.0, 0.1, renormalize_every=0.3, deltas=out.tangents[-1])
    assert largest(back.states[-1] - y0) < 1e-26
    assert largest(back.log_norms[-1] + out.log_norms[-1]) < 1e-24
    direction = back.tangents[-1, 0] / gmpy2.sqrt(np.dot(back.tangents[-1, 0], back.tangents[-1, 0]))
    assert largest(direction - out.tangents[0, 0]) < 1e-24


if __name__ == "__main__":
    test_tangent_dynamics_match_finite_differences()
    test_linear_system_exact_solution()
    test_megno_regular_and_chaotic()
    test_lorenz_lyapunov_spectrum()
    test_nbody_megno_stable_system()
