"""
tests/helpers/escape.py

Escape of one body from a three-body system: the escape radius (twice the
virial radius) and the moment when the escape is confirmed. From then on the
body has positive energy relative to the center of mass of the other two, is
beyond the escape radius and moves away.

Neither energy nor distance is enough at one instant. The energy is positive for
a while in encounters after which the body is bound again, and a bound body can
go far out and come back; hence "from then on, until the end of the states".

The three conditions (E > 0, r > 2 r_virial, r . v > 0) are those of Boekholt &
Portegies Zwart (2015), Sec. 4, for three-body systems:

    Boekholt, T., Portegies Zwart, S. (2015). On the reliability of N-body
    simulations. Computational Astrophysics and Cosmology 2, 2.
    https://doi.org/10.1186/s40668-014-0005-3

Two things differ here. They take the energy of the escaper in the barycentric
frame of the system; ``relative_energy`` is relative to the other two, whose
sign is that of the relative orbit. For the Pythagorean problem both confirm
the escape at the same time (t = 61.5). And holding until the end of the states
is an addition of this module.
"""

import numpy as np

from exotides.nbody import unpack_state


def virial_radius(masses, energy, G=1.0):
    """
    Virial radius ``G M^2 / (4 |E|)`` of a bound system of total energy ``E``:
    1 in Henon units (G = M = 1, E = -1/4), those of the reference above.
    """
    if not energy < 0:
        raise ValueError("the virial radius needs a negative total energy")
    return float(G * np.sum(masses) ** 2 / (4.0 * abs(energy)))


def escape_radius(masses, energy, G=1.0):
    """Twice the virial radius (Boekholt & Portegies Zwart 2015)."""
    return 2.0 * virial_radius(masses, energy, G)


def relative_energy(states, masses, body, G=1.0):
    """
    Energy of ``body`` relative to the center of mass of the others, per unit
    of its reduced mass, at each state. The potential uses the distance to each
    of the other bodies and, the velocity being relative, the total mass.
    """
    masses = np.asarray(masses, dtype=float)
    x, v = unpack_state(states)
    others = np.arange(len(masses)) != body
    weights = masses[others] / masses[others].sum()
    velocity = v[:, body] - np.einsum("j,tjk->tk", weights, v[:, others])
    distances = np.linalg.norm(x[:, others] - x[:, body:body + 1], axis=2)
    return 0.5 * np.sum(velocity**2, axis=1) - G * masses.sum() * np.sum(weights / distances, axis=1)


def _holds_since(condition):
    """Index from which ``condition`` holds until the end, or None."""
    failures = np.flatnonzero(~condition)
    first = int(failures[-1]) + 1 if len(failures) else 0
    return first if first < len(condition) else None


def escape_confirmed_since(states, masses, body, radius, G=1.0):
    """
    Index of the first state from which ``body`` stays unbound (positive
    ``relative_energy``), farther than
    ``radius`` from the center of mass of the system and moving away from it
    (r . v > 0), or None.
    """
    x, v = unpack_state(states)
    r = x[:, body] - np.average(x, axis=1, weights=masses)
    u = v[:, body] - np.average(v, axis=1, weights=masses)
    return _holds_since(
        (relative_energy(states, masses, body, G) > 0)
        & (np.linalg.norm(r, axis=1) > radius)
        & (np.sum(r * u, axis=1) > 0)
    )
