"""
tests/integrators/close_approach/test_switching.py

Automatic KS regularisation of any pair (exotides/integrators/close_approach/switching.py):

1. The compiled series is that of ``KSRegularizedSystem``, for any pair.
2. Two bodies: an orbit with e = 0.9999 closes, and a head-on collision
   orbit passes through the collision and comes back.
3. Five bodies over a short time: agreement with ``TidesSolver``.
4. Chaotic systems of six bodies: the pair changes many times, the energy is
   conserved, and it takes fewer steps than without regularisation.
5. The output grid does not change the integration.
6. Any G, a moving barycentre and integration backwards in time.
7. Invalid input, and too many steps, raise.
"""

import math

import numpy as np
import pytest

pytest.importorskip("numba")

from exotides.core import TidesSolver  # noqa: E402
from exotides.forces import make_nbody_mincseries  # noqa: E402
from exotides.integrators.close_approach import KSRegularizedSystem, KSSwitchingIntegrator  # noqa: E402
from exotides.integrators.close_approach import _fast_switching as fast  # noqa: E402
from exotides.nbody import compute_energy  # noqa: E402


def cluster(seed, n):
    """Bodies of different masses in a sphere, with half the kinetic energy of virial equilibrium; barycentre at rest."""
    rng = np.random.default_rng(seed)
    m = rng.uniform(0.3, 1.0, n)
    m /= m.sum()
    body = np.empty((n, 6))
    for part in (body[:, :3], body[:, 3:]):
        d = rng.normal(size=(n, 3))
        part[:] = d / np.linalg.norm(d, axis=1)[:, None] * rng.random(n)[:, None] ** (1 / 3)
    body -= m @ body
    potential = compute_energy(np.where(np.arange(6) < 3, body, 0.0).ravel(), m, 1.0)
    kinetic = 0.5 * m @ np.sum(body[:, 3:] ** 2, axis=1)
    body[:, 3:] *= math.sqrt(-0.25 * potential / kinetic)
    return m, body.ravel()


def energy_error(states, m, G=1.0):
    E = np.array([compute_energy(y, m, G) for y in states])
    return np.max(np.abs(E / E[0] - 1))


@pytest.mark.parametrize("n, pair", [(3, (0, 1)), (3, (1, 2)), (5, (1, 3))])
def test_series_of_ks_regularized_system(n, pair):
    order = 16
    m, y = cluster(1, n)
    a, b = (k.astype(np.int64) for k in np.triu_indices(n, 1))
    P = len(a) - 1
    U, X = np.zeros((order + 1, 10)), np.zeros((order + 1, 6, n - 1))
    perm, mp = np.empty(n, dtype=np.int64), np.empty(n)
    fast.to_ks(y.reshape(n, 6).T.copy(), m, *pair, 0.3, U, X, perm, mp)
    fast.ks_core(U, X, np.zeros((order, 3, n - 1)), np.zeros((order, 3)), np.zeros((order, 4)), np.zeros(order),
                 np.zeros((order, 3, P)), np.zeros((order, P)), np.zeros((order, P)), order, mp, a[1:], b[1:])
    ref = KSRegularizedSystem(n, pair=pair)
    XV = np.zeros((order + 1, ref.n_total + 1))
    ref.mincseries(0.0, ref.to_ks(y, np.r_[1.0, m], 0.3), np.r_[1.0, m], XV, order, order)
    own = np.concatenate([U, X[:, :3].transpose(0, 2, 1).reshape(order + 1, -1),
                          X[:, 3:].transpose(0, 2, 1).reshape(order + 1, -1)], axis=1)
    assert np.all(np.abs(own - XV[:, 1:]).max(axis=1) <= 1e-13 * np.abs(XV[:, 1:]).max(axis=1))
    back = np.empty((6, n))
    fast.to_cartesian(U[0], X[0], perm, mp, back)
    assert np.max(np.abs(back.T.ravel() - y)) < 1e-14


def test_very_eccentric_kepler_orbit():
    m0, m1, e = 1.0, 0.5, 0.9999
    M = m0 + m1
    rel = np.array([1.0 + e, 0.0, 0.0, 0.0, math.sqrt(M * (1.0 - e) / (1.0 + e)), 0.0])
    y0 = np.concatenate([-m1 / M * rel, m0 / M * rel])
    period = 2.0 * math.pi / math.sqrt(M)
    integrator = KSSwitchingIntegrator(2)
    t, states = integrator.integrate(y0, [1.0, m0, m1], 0.0, 20 * period, period)
    assert np.max(np.abs(states - y0)) < 1e-12
    stats = integrator.last_run_stats
    assert stats["cartesian_steps"] == 0 and stats["ks_steps"] < 200
    assert stats["regularised_time"] == pytest.approx(20 * period)
    assert [s["pair"] for s in integrator.switches] == [(0, 1)]


def test_head_on_collision_orbit():
    m0, m1 = 1.0, 0.5
    M = m0 + m1
    y0 = np.array([-m1 / M, 0, 0, 0, 0, 0, m0 / M, 0, 0, 0, 0, 0.0])   # separation 1, at rest
    period = 2.0 * math.pi * math.sqrt(0.5 ** 3 / M)
    _, states = KSSwitchingIntegrator(2).integrate(y0, [1.0, m0, m1], 0.0, 3 * period, period)
    assert np.max(np.abs(states - y0)) < 1e-12


def test_agrees_with_tides_solver():
    n = 5
    m, y = cluster(2, n)
    p = np.r_[1.0, m]
    integrator = KSSwitchingIntegrator(n)
    t, states = integrator.integrate(y, p, 0.0, 2.0, 0.25)
    plain = TidesSolver(make_nbody_mincseries(n), 6 * n, 1 + n, tolrel=1e-15, tolabs=1e-15)
    t_plain, plain_states = plain.solve(y, p, 0.0, 2.0, 0.25)
    assert np.allclose(t, t_plain, rtol=0, atol=1e-14)
    assert integrator.last_run_stats["ks_steps"] > 0
    assert np.max(np.abs(states - plain_states)) < 1e-10


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_chaotic_system(seed):
    n = 6
    m, y = cluster(seed, n)
    integrator = KSSwitchingIntegrator(n, tolrel=1e-13, tolabs=1e-13)
    _, states = integrator.integrate(y, np.r_[1.0, m], 0.0, 30.0, 1.0)
    stats = integrator.last_run_stats
    pairs = {s["pair"] for s in integrator.switches}
    never = KSSwitchingIntegrator(n, tolrel=1e-13, tolabs=1e-13, enter=1e-9)      # no pair is ever that much faster
    never.integrate(y, np.r_[1.0, m], 0.0, 30.0, 1.0)
    print(f"seed {seed}: energy {energy_error(states, m):.1e}, {stats}, {len(pairs)} pairs; "
          f"without regularisation {never.last_run_stats['accepted_steps']} steps")
    assert energy_error(states, m) < 1e-9
    assert stats["switches"] == len(integrator.switches) > 5 and len(pairs) > 2
    assert stats["accepted_steps"] == stats["cartesian_steps"] + stats["ks_steps"]
    assert never.last_run_stats["ks_steps"] == 0
    assert stats["accepted_steps"] < never.last_run_stats["accepted_steps"]


def test_output_grid_does_not_change_the_integration():
    m, y = cluster(3, 6)
    integrator = KSSwitchingIntegrator(6, tolrel=1e-13, tolabs=1e-13)
    runs = []
    for dt in (0.03125, 1.0, 16.0):
        _, states = integrator.integrate(y, np.r_[1.0, m], 0.0, 16.0, dt)
        runs.append((states[-1], integrator.last_run_stats["accepted_steps"], integrator.switches))
    for state, steps, switches in runs[1:]:
        assert np.array_equal(state, runs[0][0]) and steps == runs[0][1] and switches == runs[0][2]


def test_units_moving_barycentre_and_backwards():
    n, G = 4, 39.5
    m, y = cluster(6, n)
    integrator = KSSwitchingIntegrator(n)
    _, states = integrator.integrate(y, np.r_[1.0, m], 0.0, 2.0, 0.5)

    # The same motion with another G (time scales as G^-1/2), from another origin and with a drift.
    scale = np.tile([1.0] * 3 + [math.sqrt(G)] * 3, n)
    shift, drift = np.array([3.0, -2.0, 1.0]), np.array([0.5, 0.25, -1.0])
    moved = (y * scale).reshape(n, 6) + np.concatenate([shift, drift])
    t, other = integrator.integrate(moved.ravel(), np.r_[G, m], 1.0, 1.0 + 2.0 / math.sqrt(G), 0.5 / math.sqrt(G))
    expected = (states * scale).reshape(-1, n, 6) + np.concatenate([shift, drift])
    expected[:, :, :3] += (t - 1.0)[:, None, None] * drift
    assert np.max(np.abs(other - expected.reshape(len(t), -1)) / np.tile([1.0] * 3 + [math.sqrt(G)] * 3, n)) < 1e-10
    assert all(1.0 <= s["time"] <= t[-1] for s in integrator.switches)

    # Backwards: straight back to the start.
    t, back = integrator.integrate(states[-1], np.r_[1.0, m], 2.0, 0.0, -0.5)
    assert np.allclose(t, [2.0, 1.5, 1.0, 0.5, 0.0], rtol=0, atol=1e-15)
    assert np.max(np.abs(back[::-1] - states)) < 1e-10


def test_invalid_input():
    m, y = cluster(7, 3)
    p = np.r_[1.0, m]
    for kwargs in (dict(n_bodies=1), dict(n_bodies=3, enter=1.5), dict(n_bodies=3, leave=0.0), dict(n_bodies=3, tolrel=0.0)):
        with pytest.raises(ValueError):
            KSSwitchingIntegrator(**kwargs)
    integrator = KSSwitchingIntegrator(3)
    together = y.copy()
    together[6:9] = together[0:3]
    for args in ((y[:12], p, 0.0, 1.0, 0.5), (y, p[:3], 0.0, 1.0, 0.5), (y, np.r_[1.0, 0.0, m[1:]], 0.0, 1.0, 0.5),
                 (y, p, 0.0, 1.0, 0.3), (y, p, 0.0, 1.0, -0.5), (together, p, 0.0, 1.0, 0.5)):
        with pytest.raises(ValueError):
            integrator.integrate(*args)
    with pytest.raises(RuntimeError, match="max_steps"):
        KSSwitchingIntegrator(3, max_steps=5).integrate(y, p, 0.0, 100.0, 1.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
