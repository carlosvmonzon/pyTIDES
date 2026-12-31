"""
tests/helpers/orbital_analysis.py

Osculating-orbit analysis shared across tests that need more than a saved
plot from exotides.plotting.plot_orbital_elements (e.g. computing a precession
*rate*, or comparing two runs' angle time series directly). Consolidates
what used to be two near-duplicate eccentricity-vector-angle computations
(test_relativity.py's measure_precession_per_orbit and a locally nested
pericenter_angles helper).
"""

import math

import numpy as np

from exotides.nbody import unpack_state


def eccentricity_vector_angles(positions, velocities, mu, body_idx=1, parent_idx=0):
    """
    Unwrapped in-plane eccentricity-vector angle (pericenter longitude) time
    series for one body relative to another. Used instead of the osculating
    argument-of-pericenter from cartesian_to_keplerian, since aop/lan are
    degenerate for a planar orbit (i=0 -> ascending node undefined) -- the
    eccentricity vector's angle in the orbital plane has no such
    degeneracy.
    """
    n = len(positions)
    angle = np.empty(n)
    for idx in range(n):
        r_vec = positions[idx, body_idx] - positions[idx, parent_idx]
        v_vec = velocities[idx, body_idx] - velocities[idx, parent_idx]
        r = np.linalg.norm(r_vec)
        h_vec = np.cross(r_vec, v_vec)
        e_vec = np.cross(v_vec, h_vec) / mu - r_vec / r
        angle[idx] = math.atan2(e_vec[1], e_vec[0])
    return np.unwrap(angle)


def precession_rate(t_hist, positions, velocities, mu, body_idx=1, parent_idx=0):
    """Linear-fit precession rate (rad per unit time) of the pericenter longitude."""
    angles = eccentricity_vector_angles(positions, velocities, mu, body_idx, parent_idx)
    rate, _ = np.polyfit(t_hist, angles, 1)
    return rate


def node_and_aop(t_hist, states, mu, body_idx=1, parent_idx=0, axis=(0.0, 0.0, 1.0)):
    """
    Unwrapped osculating node and argument of pericentre of ``body_idx``
    around ``parent_idx``, measured in the equatorial frame of ``axis``.
    """
    positions, velocities = unpack_state(states)
    k = np.asarray(axis, dtype=np.float64)
    # Orthonormal equatorial basis (x_eq, y_eq, k).
    helper = np.array([1.0, 0.0, 0.0]) if abs(k[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_eq = np.cross(helper, k)
    x_eq /= np.linalg.norm(x_eq)
    y_eq = np.cross(k, x_eq)

    r = positions[:, body_idx] - positions[:, parent_idx]
    v = velocities[:, body_idx] - velocities[:, parent_idx]
    h = np.cross(r, v)
    line = np.cross(k, h)  # points to the ascending node
    node = np.arctan2(line @ y_eq, line @ x_eq)
    ecc = np.cross(v, h) / mu - r / np.linalg.norm(r, axis=1)[:, None]
    hhat = h / np.linalg.norm(h, axis=1)[:, None]
    nhat = line / np.linalg.norm(line, axis=1)[:, None]
    aop = np.arctan2(np.einsum("ij,ij->i", np.cross(nhat, ecc), hhat), np.einsum("ij,ij->i", nhat, ecc))
    return np.unwrap(node), np.unwrap(aop)


def node_and_aop_rates(t_hist, states, mu, **kwargs):
    """Linear-fit rates of the node and of the argument of pericentre."""
    node, aop = node_and_aop(t_hist, states, mu, **kwargs)
    return np.polyfit(t_hist, node, 1)[0], np.polyfit(t_hist, aop, 1)[0]


def inner_eccentricity(states, masses, G=1.0):
    """Eccentricity vectors of the orbit of body 1 around body 0, one row per state."""
    r, v = states[:, 6:9] - states[:, 0:3], states[:, 9:12] - states[:, 3:6]
    return np.cross(v, np.cross(r, v)) / (G * (masses[0] + masses[1])) - r / np.linalg.norm(r, axis=1)[:, None]
