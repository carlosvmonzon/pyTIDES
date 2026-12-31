"""
tests/physics/test_eih.py

Verification of the full 1PN (Einstein-Infeld-Hoffmann) equations of motion
(``eih_mincseries`` in src/exotides/relativity.py, ``physics="eih"``).

Checks:
1. Two bodies of comparable mass: the measured apsidal precession converges
   to the total-mass GR rate 6*pi*G*(m1 + m2) / (c^2 a (1 - e^2)) as c grows,
   for an equal-mass pair and a pair with mass ratio 2.5. The pairwise
   "dominant mass" correction (physics="pn") is biased here (about 1.333
   and 0.850 of the GR rate, see test_relativity.py).
2. Test-particle limit: EIH and the pairwise correction agree.
3. Three bodies, through the hierarchy-template API: the relativistic
   precession of an S-type planet in a wide binary of comparable masses
   (1PN run minus Newtonian run) matches the GR rate, and physics="eih"
   raises no dominant-mass quality warning.
4. Sun-Mercury with the real speed of light: no precession without
   relativity, and about 43 arcsec per century with both the pairwise
   correction and EIH.
5. physics="eih" requires the speed of light.

Except in check 4, an artificially small speed of light makes the precession
measurable over a few tens of orbits, as in test_relativity.py.
"""

import math
import sys
import warnings
from pathlib import Path

import pytest

from exotides.core import TidesSolver
from exotides.hierarchy import HierarchicalSystemTemplates
from exotides.nbody import nbody_mincseries, nbody_pn_mincseries, unpack_state
from exotides.relativity import append_pn_params, eih_mincseries, gr_precession_rate_per_orbit

# tests/ on sys.path for the shared helpers package, also when this file runs as a script.
_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from helpers import build_two_body_system, precession_rate  # noqa: E402

A, E = 1.0, 0.4
SOLVER = dict(tolrel=1e-13, tolabs=1e-13, maxord=28, minord=8)


def two_body_ratio(mincseries, m1, m2, c_light, n_orbits=40):
    """Measured precession per orbit over the total-mass GR rate."""
    v_init, p_init, _ = build_two_body_system(mass_star=m1, mass_planet=m2, a=A, e=E)
    p_init = append_pn_params(p_init, c_light)
    total = m1 + m2
    period = 2.0 * math.pi * math.sqrt(A ** 3 / total)
    solver = TidesSolver(mincseries_func=mincseries, nvar=len(v_init), npar=len(p_init), **SOLVER)
    t_hist, states = solver.solve(v_init, p_init, tini=0.0, tend=n_orbits * period, dt=period / 20.0)
    positions, velocities = unpack_state(states)
    measured = precession_rate(t_hist, positions, velocities, total) * period
    return measured / gr_precession_rate_per_orbit(1.0, total, A, E, c_light)


def test_eih_comparable_masses_converge_to_gr():
    equal_100 = two_body_ratio(eih_mincseries, 1.0, 1.0, 100.0)
    equal_400 = two_body_ratio(eih_mincseries, 1.0, 1.0, 400.0)
    unequal_400 = two_body_ratio(eih_mincseries, 1.0, 0.4, 400.0)
    assert abs(equal_400 - 1.0) < 2e-3, f"equal masses, c=400: ratio {equal_400:.6f}"
    assert abs(unequal_400 - 1.0) < 2e-3, f"mass ratio 2.5, c=400: ratio {unequal_400:.6f}"
    # The residual is a higher post-Newtonian order: it must shrink as c grows.
    assert abs(equal_400 - 1.0) < 0.1 * abs(equal_100 - 1.0), (
        f"no convergence with c: |ratio-1| = {abs(equal_100 - 1):.2e} (c=100), {abs(equal_400 - 1):.2e} (c=400)"
    )
    return equal_100, equal_400, unequal_400


def test_eih_matches_pairwise_in_test_particle_limit():
    eih = two_body_ratio(eih_mincseries, 1.0, 1.0e-6, 100.0)
    pairwise = two_body_ratio(nbody_pn_mincseries, 1.0, 1.0e-6, 100.0)
    assert abs(eih - pairwise) < 1e-5, f"test-particle limit: EIH {eih:.8f} vs pairwise {pairwise:.8f}"
    return eih, pairwise


def test_eih_three_body_through_template():
    key = "binary_s_planet_primary"
    masses = [1.0, 0.5, 1.0e-6]
    elements = {
        0: None,
        1: {"a": 20.0, "e": 0.2, "i": 0.0, "lan": 0.0, "aop": 1.0, "ta": 2.0},
        2: {"a": A, "e": E, "i": 0.0, "lan": 0.0, "aop": 0.0, "ta": 0.0},
    }
    c_light = 400.0
    period = 2.0 * math.pi * math.sqrt(A ** 3 / masses[0])

    rates = {}
    for physics in ("newtonian", "eih"):
        extra = {} if physics == "newtonian" else {"speed_of_light": c_light}
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # EIH must not raise the dominant-mass warning
            t_hist, states, _, nodes = HierarchicalSystemTemplates.solve_nbody(
                key, masses, elements=elements, tend=40 * period, dt=period / 20.0,
                physics=physics, **SOLVER, **extra,
            )
        positions, velocities = unpack_state(states)
        names = [node.name for node in nodes]
        rates[physics] = precession_rate(
            t_hist, positions, velocities, masses[0] + masses[2],
            body_idx=names.index("Planet A"), parent_idx=names.index("Star A"),
        ) * period

    analytic = gr_precession_rate_per_orbit(1.0, masses[0] + masses[2], A, E, c_light)
    ratio = (rates["eih"] - rates["newtonian"]) / analytic
    assert abs(ratio - 1.0) < 2e-3, f"three-body EIH relativistic precession ratio {ratio:.6f}"
    return ratio


# Sun-Mercury with the real speed of light, in units G = 1, M_sun, au and
# yr/(2 pi): the unit of velocity is 2 pi au/yr (Julian year).
AU_KM = 149597870.7
YEAR_S = 365.25 * 86400.0
C_REAL = 299792.458 / (2.0 * math.pi * AU_KM / YEAR_S)
MERCURY = dict(mass=1.6601e-7, a=0.387098, e=0.205630)
ARCSEC = 180.0 / math.pi * 3600.0


def mercury_precession(physics, n_orbits=50):
    """Apsidal precession of Mercury in arcsec per century for ``physics`` in (None, "pn", "eih")."""
    m, a, e = MERCURY["mass"], MERCURY["a"], MERCURY["e"]
    v_init, p_init, _ = build_two_body_system(mass_star=1.0, mass_planet=m, a=a, e=e)
    generator = {None: nbody_mincseries, "pn": nbody_pn_mincseries, "eih": eih_mincseries}[physics]
    if physics is not None:
        p_init = append_pn_params(p_init, C_REAL)
    period = 2.0 * math.pi * math.sqrt(a ** 3 / (1.0 + m))
    solver = TidesSolver(mincseries_func=generator, nvar=len(v_init), npar=len(p_init),
                         tolrel=1e-15, tolabs=1e-15, maxord=30, minord=10)
    t_hist, states = solver.solve(v_init, p_init, tini=0.0, tend=n_orbits * period, dt=period / 20.0)
    positions, velocities = unpack_state(states)
    rate = precession_rate(t_hist, positions, velocities, 1.0 + m)  # rad per time unit
    return rate * 200.0 * math.pi * ARCSEC  # one century = 100 yr = 200 pi time units


def test_mercury_perihelion():
    """
    Sun-Mercury two-body system with the real speed of light: no precession
    without relativity, and the GR value (about 43 arcsec per century) with
    both the pairwise correction and EIH, which coincide in this
    dominant-mass limit.
    """
    m, a, e = MERCURY["mass"], MERCURY["a"], MERCURY["e"]
    period_units = 2.0 * math.pi * math.sqrt(a ** 3 / (1.0 + m))
    orbits_per_century = 200.0 * math.pi / period_units
    analytic = gr_precession_rate_per_orbit(1.0, 1.0 + m, a, e, C_REAL) * orbits_per_century * ARCSEC

    newtonian = mercury_precession(None)
    pairwise = mercury_precession("pn")
    eih = mercury_precession("eih")
    assert abs(newtonian) < 1e-3 * analytic, f"Newtonian precession {newtonian:.4g} arcsec/century"
    for label, value in (("pairwise", pairwise), ("EIH", eih)):
        assert abs(value / analytic - 1.0) < 1e-3, (
            f"{label}: {value:.4f} arcsec/century vs GR {analytic:.4f}"
        )
    assert abs(eih - pairwise) < 1e-3 * analytic, f"EIH {eih:.6f} vs pairwise {pairwise:.6f}"
    return analytic, newtonian, pairwise, eih


def test_eih_requires_speed_of_light():
    with pytest.raises(ValueError, match="speed_of_light"):
        HierarchicalSystemTemplates.solve_nbody(
            "binary_star", [1.0, 1.0],
            elements={1: {"a": 1.0, "e": 0.4, "i": 0.0, "lan": 0.0, "aop": 0.0, "ta": 0.0}},
            physics="eih", tend=0.1, dt=0.1,
        )


def main():
    equal_100, equal_400, unequal_400 = test_eih_comparable_masses_converge_to_gr()
    print(f"two bodies, equal masses: ratio {equal_100:.6f} (c=100), {equal_400:.6f} (c=400)")
    print(f"two bodies, mass ratio 2.5: ratio {unequal_400:.6f} (c=400)")
    eih, pairwise = test_eih_matches_pairwise_in_test_particle_limit()
    print(f"test-particle limit (c=100): EIH {eih:.8f}, pairwise {pairwise:.8f}")
    print(f"three bodies (S-type planet in a wide binary, c=400): ratio {test_eih_three_body_through_template():.6f}")
    analytic, newtonian, pairwise, eih = test_mercury_perihelion()
    print(f"Mercury perihelion (arcsec/century): Newtonian {newtonian:.4f}, pairwise {pairwise:.4f}, "
          f"EIH {eih:.4f}, GR formula {analytic:.4f}")
    test_eih_requires_speed_of_light()
    print("physics='eih' without speed_of_light raises ValueError: OK")


if __name__ == "__main__":
    main()
