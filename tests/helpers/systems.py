"""
tests/helpers/systems.py

Generic HierarchicalSystem builder, consolidating the "add N bodies, then
generate()" pattern that used to be hand-rolled once per test file
(build_kozai_system, build_two_body, build_triple_system, ...), plus a
``build_two_body_system`` convenience specialization for the common bare
star+planet case; ``kepler_state``/``triple_state``, quick barycentric
states of a Kepler orbit and of a hierarchical triple from mean anomalies;
and ``orbit_samples``, points of an orbit to average over it.
"""

import math

import numpy as np

from exotides.orbital import HierarchicalSystem


def _orbit_axes(e, i, omega, Omega):
    """Unit vector to the pericentre and, times sqrt(1 - e^2), the one 90 degrees ahead."""
    ci, si, cw, sw, cO, sO = (math.cos(i), math.sin(i), math.cos(omega), math.sin(omega),
                              math.cos(Omega), math.sin(Omega))
    P = np.array([cw * cO - sw * sO * ci, cw * sO + sw * cO * ci, sw * si])
    Q = np.array([-sw * cO - cw * sO * ci, -sw * sO + cw * cO * ci, cw * si])
    return P, math.sqrt(1.0 - e * e) * Q


def kepler_state(GM, a, e, i, omega, Omega, mean_anomaly):
    """Relative position and velocity of a Kepler orbit (angles in radians)."""
    E = mean_anomaly
    for _ in range(50):
        E -= (E - e * math.sin(E) - mean_anomaly) / (1.0 - e * math.cos(E))
    P, Q = _orbit_axes(e, i, omega, Omega)
    r = a * ((math.cos(E) - e) * P + math.sin(E) * Q)
    v = math.sqrt(GM / a) / (1.0 - e * math.cos(E)) * (-math.sin(E) * P + math.cos(E) * Q)
    return r, v


def orbit_samples(a, e, i, omega, Omega, n):
    """Positions at n equally spaced eccentric anomalies, with mean-anomaly weights: averages by quadrature."""
    E = 2.0 * np.pi * np.arange(n) / n
    P, Q = _orbit_axes(e, i, omega, Omega)
    return a * ((np.cos(E) - e)[:, None] * P + np.sin(E)[:, None] * Q), (1.0 - e * np.cos(E)) / n


def triple_state(masses, inner, outer):
    """
    Barycentric state (G = 1) of a triple: bodies 0 and 1 on the inner orbit
    ``inner``, body 2 around their barycentre on ``outer``, each given as
    ``(a, e, i, omega, Omega, mean_anomaly)``.
    """
    m0, m1, m2 = masses
    M12, M = m0 + m1, m0 + m1 + m2
    r1, v1 = kepler_state(M12, *inner)
    r2, v2 = kepler_state(M, *outer)
    return np.concatenate([-m1 / M12 * r1 - m2 / M * r2, -m1 / M12 * v1 - m2 / M * v2,
                           m0 / M12 * r1 - m2 / M * r2, m0 / M12 * v1 - m2 / M * v2,
                           M12 / M * r2, M12 / M * v2])


def build_system(bodies, G=1.0):
    """
    Build barycentric initial conditions for a chain/tree of bodies.

    Parameters
    ----------
    bodies : sequence of dict
        One entry per body, added in order (parents must come before their
        children), each with keys ``name``, ``mass``, and optionally
        ``parent_name`` (``None``/omitted for the root) and ``elements``
        (required for every non-root body: a dict with ``a, e, i, lan,
        aop, ta``).
    G : float
        Gravitational constant.

    Returns
    -------
    v_init, p_init, nodes
        Same as ``HierarchicalSystem.generate()``.
    """
    system = HierarchicalSystem(G=G)
    for body in bodies:
        system.add_body(
            body["name"],
            mass=body["mass"],
            parent_name=body.get("parent_name"),
            elements=body.get("elements"),
        )
    return system.generate()


def build_two_body_system(
    mass_star=1.0, mass_planet=1.0e-6, a=1.0, e=0.4, i=0.0, lan=0.0, aop=0.0, ta=0.0, G=1.0,
):
    """
    Convenience wrapper around ``build_system`` for the common "bare star +
    one planet, no hierarchy template" case -- e.g. testing a physics
    correction (1PN, ...) in isolation, without going through
    ``exotides.hierarchy.HierarchicalSystemTemplates``.
    """
    return build_system([
        {"name": "Star", "mass": mass_star},
        {
            "name": "Planet", "mass": mass_planet, "parent_name": "Star",
            "elements": {"a": a, "e": e, "i": i, "lan": lan, "aop": aop, "ta": ta},
        },
    ], G=G)
