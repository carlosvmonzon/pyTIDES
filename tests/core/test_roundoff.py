"""
tests/core/test_roundoff.py

Round-off behaviour of ``TidesSolver`` in long, round-off-dominated
integrations (tolerance 1e-16, so truncation errors are negligible):

- Brouwer's law: with unbiased round-off, the energy error of an ensemble of
  orbits grows like a random walk, ~t^(1/2); a bias (a systematic rounding
  direction) shows up as ~t growth. Checked on a Kepler orbit (two bodies,
  barycentric), with and without the compensated summation of the state
  (``compensated_summation``), which must not be worse (it halves the
  spread here).
- A barycentre far from the origin makes the positions large next to the
  orbit, so every force is evaluated at positions rounded on the scale of
  the offset: the energy then drifts linearly, which the compensated
  summation cannot prevent. In Jacobi coordinates
  (exotides/jacobi.py) the orbit is integrated as a relative vector and the
  offset only enters the barycentre, which moves uniformly: no drift.
- Time reversibility: integrating forward and then back to the start must
  recover the initial state to near round-off.

Each check prints the growth exponent and ratios it uses.
"""

import math

import numpy as np

from exotides.core import TidesSolver
from exotides.jacobi import JacobiTransform, make_jacobi_mincseries
from exotides.nbody import compute_energy, nbody_mincseries
from exotides.orbital import keplerian_to_cartesian

MASSES = (1.0, 1.0e-3)
MU = MASSES[0] + MASSES[1]
PERIOD = 2.0 * math.pi / math.sqrt(MU)
TOL = 1e-16


def kepler_state(true_anomaly, e=0.1, offset=0.0):
    """Barycentric two-body state (packed like pack_state), shifted by ``offset`` along x."""
    r, v = keplerian_to_cartesian(1.0, e, 0.3, 0.2, 0.1, true_anomaly, MU)
    f = MASSES[1] / MU
    state = np.concatenate([-f * r, -f * v, (1.0 - f) * r, (1.0 - f) * v])
    state[0] += offset
    state[6] += offset
    return state


def energy_errors(n_orbits, n_traj, coordinates="barycentric", offset=0.0, compensated=True, n_out=32):
    """Relative energy errors at n_out output times for n_traj orbits (rows)."""
    p = np.array([1.0, *MASSES])
    tend = n_orbits * PERIOD
    transform = JacobiTransform.from_tree(list(MASSES), (0, 1))
    errors = []
    for k in range(n_traj):
        v = kepler_state(0.37 * k, offset=offset)
        if coordinates == "jacobi":
            f, y0 = make_jacobi_mincseries(transform), transform.to_jacobi(v)
            groups = transform.error_groups()
        else:
            f, y0, groups = nbody_mincseries, v, None
        solver = TidesSolver(f, 12, 3, tolrel=TOL, tolabs=TOL, error_groups=groups,
                             compensated_summation=compensated)
        t, states = solver.solve(y0, p, 0.0, tend, tend / n_out)
        energy = (transform.energy(states, 1.0) if coordinates == "jacobi"
                  else compute_energy(states, MASSES, 1.0))
        errors.append(energy[1:] / energy[0] - 1.0)
    return t[1:] / PERIOD, np.array(errors)


def growth(times, errors):
    """(log-log slope of the ensemble rms, |mean| / rms at the end, final rms)."""
    rms = np.sqrt(np.mean(errors ** 2, axis=0))
    slope = np.polyfit(np.log(times), np.log(rms), 1)[0]
    return slope, abs(np.mean(errors[:, -1])) / rms[-1], rms[-1]


def test_brouwer_law_kepler():
    results = {}
    for compensated in (False, True):
        times, errors = energy_errors(300, 12, compensated=compensated)
        results[compensated] = growth(times, errors)
        slope, bias, rms = results[compensated]
        print(f"compensated={compensated}: slope={slope:.2f}, |mean|/rms={bias:.2f}, rms={rms:.2e}")
        # Random walk: slope ~0.5 (a bias would give ~1).
        assert slope < 0.8, f"energy error grows like t^{slope:.2f}"
        assert rms < 1e-13
    assert results[True][2] <= results[False][2], "compensated summation made the error larger"


def test_offset_barycentre_drifts_but_not_in_jacobi_coordinates():
    offset = 100.0
    times, errors = energy_errors(150, 8, offset=offset)
    slope_b, bias_b, rms_b = growth(times, errors)
    times, errors = energy_errors(150, 8, coordinates="jacobi", offset=offset)
    slope_j, bias_j, rms_j = growth(times, errors)
    print(f"barycentric, offset {offset:g}: slope={slope_b:.2f}, |mean|/rms={bias_b:.2f}, rms={rms_b:.2e}")
    print(f"jacobi,      offset {offset:g}: slope={slope_j:.2f}, |mean|/rms={bias_j:.2f}, rms={rms_j:.2e}")
    # Barycentric: linear drift, two orders of magnitude above round-off.
    assert slope_b > 0.8 and rms_b > 1e-13
    # Jacobi: random walk at round-off level, as without any offset.
    assert slope_j < 0.8 and rms_j < 1e-14


def test_time_reversibility():
    p = np.array([1.0, *MASSES])
    v0 = kepler_state(0.0, e=0.5)
    tend = 20 * PERIOD
    solver = TidesSolver(nbody_mincseries, 12, 3, tolrel=TOL, tolabs=TOL)
    _, forward = solver.solve(v0, p, 0.0, tend, tend)
    _, backward = solver.solve(forward[-1], p, tend, 0.0, tend)
    error = np.max(np.abs(backward[-1] - v0))
    print(f"forward/backward over 20 orbits (e=0.5): max state error {error:.2e}")
    assert error < 1e-11


if __name__ == "__main__":
    test_brouwer_law_kepler()
    test_offset_barycentre_drifts_but_not_in_jacobi_coordinates()
    test_time_reversibility()
