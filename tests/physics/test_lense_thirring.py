"""
tests/physics/test_lense_thirring.py

Lense-Thirring force of a rotating body (exotides.forces.lense_thirring):

1. The node and the pericentre precess at the first-order rates of Barker &
   O'Connell (1975), from a test particle to equal masses, where the factor
   1 + 3 m2 / (4 m1) tests the reaction on the rotating body.
2. The node of LAGEOS advances 31 mas per year.
3. The linear momentum, with its spin-orbit term, is conserved in a
   three-body system with two rotating bodies.
4. With EIH and J2, Jacobi coordinates and double-double arithmetic give the
   trajectory of barycentric double precision.
5. Invalid arguments raise.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from exotides.core import HAS_GMPY2
from exotides.forces import lense_thirring
from exotides.hierarchy import HierarchicalSystemTemplates
from exotides.nbody import unpack_state

# tests/ on sys.path for the shared helpers package, also when this file runs as a script.
_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from helpers import node_and_aop_rates  # noqa: E402

SOLVER = dict(tolrel=1e-14, tolabs=1e-14, maxord=28)


def orbit(a, e, i):
    return {1: {"a": a, "e": e, "i": i, "lan": 0.4, "aop": 0.6, "ta": 0.0}}


@pytest.mark.parametrize("m2", [1e-9, 0.5, 1.0])
def test_secular_rates(m2):
    a, e, i, c, s = 1.0, 0.3, 0.7, 100.0, 1e-2
    period = 2.0 * math.pi * math.sqrt(a ** 3 / (1.0 + m2))
    t_hist, states, p, _ = HierarchicalSystemTemplates.solve_nbody(
        "star_planet", [1.0, m2], elements=orbit(a, e, i), tend=60 * period, dt=period / 20,
        forces=[lense_thirring(0, (0.0, 0.0, s), c)], **SOLVER)
    assert list(p[-4:]) == [c, 0.0, 0.0, s]
    node, aop = node_and_aop_rates(t_hist, states, 1.0 + m2)
    expected = 2.0 * s / (c ** 2 * a ** 3 * (1.0 - e * e) ** 1.5) * (1.0 + 0.75 * m2)
    print(f"m2 = {m2}: node ratio {node / expected:.6f}, "
          f"pericentre ratio {aop / (-3.0 * math.cos(i) * expected):.6f}")
    assert abs(node / expected - 1.0) < 2e-3
    assert abs(aop / (-3.0 * math.cos(i) * expected) - 1.0) < 2e-3


def test_lageos_node():
    """Units km, s and Earth masses; angular momentum of the Earth 5.86e33 kg m^2/s."""
    mu, c, a = 398600.4418, 299792.458, 12270.0
    s = 5.86e33 / 5.972e24 * 1e-6
    period = 2.0 * math.pi * math.sqrt(a ** 3 / mu)
    t_hist, states, _, _ = HierarchicalSystemTemplates.solve_nbody(
        "star_planet", [1.0, 1e-22], G=mu, elements=orbit(a, 0.0045, math.radians(109.84)),
        tend=100 * period, dt=period / 10, forces=[lense_thirring(0, (0.0, 0.0, s), c)], **SOLVER)
    node, _ = node_and_aop_rates(t_hist, states, mu)
    mas_per_year = math.degrees(node) * 3.6e6 * 365.25 * 86400.0
    print(f"LAGEOS: {mas_per_year:.2f} mas/yr")
    assert abs(mas_per_year - 30.7) < 0.3


def test_momentum_with_spin_orbit_term():
    masses, c = [1.0, 0.5, 0.01], 10.0
    spins = {0: np.array([0.1, -0.2, 0.3]), 1: np.array([0.0, 0.3, 0.1])}
    _, states, _, _ = HierarchicalSystemTemplates.solve_nbody(
        "binary_p_planet", masses, tend=30.0, dt=1.0,
        forces=[lense_thirring(o, s, c) for o, s in spins.items()], **SOLVER)
    positions, velocities = unpack_state(states)
    plain = np.einsum("i,tic->tc", masses, velocities)
    total = plain.copy()
    for o, s in spins.items():
        for j in range(3):
            if j != o:
                d = positions[:, j] - positions[:, o]
                r3 = np.linalg.norm(d, axis=1)[:, None] ** 3
                total -= masses[o] * masses[j] * np.cross(s, d) / (c ** 2 * r3)
    drift, plain_drift = np.max(np.abs(total - total[0])), np.max(np.abs(plain - plain[0]))
    print(f"momentum drift {drift:.1e} (without the spin-orbit term {plain_drift:.1e})")
    assert drift < 1e-12 and plain_drift > 1e6 * drift


@pytest.mark.parametrize("options", [{"coordinates": "jacobi"},
                                     pytest.param({"precision": "dd"}, marks=pytest.mark.skipif(
                                         not HAS_GMPY2, reason="requires gmpy2"))])
def test_combined_with_eih_and_j2(options):
    c = 100.0

    def run(forces, **extra):
        settings = SOLVER if extra.get("precision") != "dd" else {}
        return HierarchicalSystemTemplates.solve_nbody(
            "star_two_planets", [1.0, 1e-3, 2e-3], tend=5.0, dt=1.0, physics="eih", speed_of_light=c,
            oblateness={0: {"J2": 1e-3, "radius": 0.05, "axis": (0.0, 0.0, 1.0)}},
            forces=forces, **settings, **extra)[1].astype(float)

    force = lense_thirring(0, (0.0, 0.01, 0.1), c)
    reference = run([force])
    assert np.max(np.abs(run([force], **options) - reference)) < 1e-11
    assert np.max(np.abs(run([]) - reference)) > 1e-6


def test_invalid_arguments_raise():
    with pytest.raises(ValueError, match="3-vector"):
        lense_thirring(0, (0.0, 1.0), 100.0)
    with pytest.raises(ValueError, match="speed_of_light"):
        lense_thirring(0, (0.0, 0.0, 1.0), 0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
