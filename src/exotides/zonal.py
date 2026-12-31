"""
exotides/zonal.py

Oblate bodies (zonal harmonics J2, J3, J4, ...) in the N-body problem,
Newtonian or with either 1PN model of exotides/relativity.py.

Physical model
--------------
An axisymmetric body o (mass m_o, equatorial radius R, zonal coefficients
J_n, unit spin axis k fixed in the integration frame) has the external
potential

    Phi_o(r) = -(G m_o / r) [1 - sum_n J_n (R/r)^n P_n(s/r)],

with P_n the Legendre polynomials, d = r_j - r_o, r = |d| and s = d.k. The
even harmonics describe the flattening and the odd ones the asymmetry
between the two hemispheres. The harmonic n gives every other body j the
extra acceleration

    a_j = G m_o f(d),
    f(d) = J_n R^n / r^(n+3) [P'_(n+1)(s/r) d - r P'_n(s/r) k],

and the oblate body the reaction a_o = -G m_j f(d), so that linear momentum
is conserved. For n = 2 this is -(3/2) J2 R^2 / r^5 [(1 - 5 s^2/r^2) d +
2 s k]. The corresponding potential energy of the pair, added to the
Newtonian one, is

    U_oj = (G m_o m_j / r) sum_n J_n (R/r)^n P_n(s/r).

The sum is evaluated without square roots, with D_n = (R/r)^(n-1) P'_n(s/r):
D_1 = 1, D_2 = 3 z and n D_(n+1) = (2n + 1) z D_n - (n + 1) w D_(n-1), where
z = R s/r^2 and w = R^2/r^2, so each degree up to the highest one adds two
series products per pair.

Any number of bodies may be oblate, and each acts on all the others. The
spin axes are held fixed (no precession of the oblate bodies themselves),
and the interaction between two bulges (of order J2 J2') is neglected. With
fixed axes and Newtonian gravity, the total energy
(``zonal_potential_energy`` plus the Newtonian energy) and linear momentum
are conserved; of the total angular momentum, only the component along k is
(when every oblate body shares the same axis), because the bulge exerts
torques that a fixed axis cannot absorb. Harmonics that depend on the
longitude (C22, ...) are not included: they need the rotation angle of the
body.

The right-hand side is written in plain Python (``add_zonal_accelerations``,
combined with the point-mass gravity by exotides/forces.py) and its Taylor
series generator is built by exotides.generic.make_mincseries, so it works
in double (compiled, with Numba) and in arbitrary precision.

Combination with relativity
---------------------------
``relativity="pn"`` (pairwise "dominant mass" correction) or ``"eih"`` (full
Einstein-Infeld-Hoffmann equations) replaces the Newtonian point-mass part
by the corresponding 1PN accelerations of exotides/relativity.py, and the
zonal terms are added to them. The cross terms between the two, of order
J_n (v/c)^2, are neglected: in particular the Newtonian accelerations inside
the EIH terms are those of point masses. Energy is then no longer the
conserved quantity of ``zonal_potential_energy``.

Parameter layout
----------------
After the usual N-body parameters and, with relativity, the speed of light
(as in exotides/relativity.py), one block per oblate body, in increasing
body index, with its coefficients in increasing degree:

    p = [G, m0, ..., mN-1, (c,)  J2_a, (J3_a, ...) R_a, kx_a, ky_a, kz_a,  J2_b, ...]

Which bodies are oblate, and which harmonics each one has, is part of the
generator, not of ``p``: the ``oblate`` argument of ``make_zonal_mincseries``
and of exotides/forces.py, in any of the forms of ``zonal_structure``.
``append_zonal_params`` builds the trailing blocks from a user-facing
specification such as::

    oblateness = {0: {"J2": 1.4697e-2, "J4": -5.87e-4, "J6": 3.4e-5, "radius": 4.78e-4, "i": 0.05, "lan": 0.0},
                  1: {"J2": 1.0e-3, "radius": 1.0e-5}}

with any harmonics ``"J2"``, ``"J3"``, ... (at least one), where the equator
orientation is given either as ``"axis"`` (a vector, normalised here) or as
the inclination ``"i"`` and node ``"lan"`` of the equatorial plane, with the
same convention as orbital elements (so an equator aligned with an orbit
uses that orbit's i and lan).

Copyright (C) 2026  Carlos Vazquez Monzon

This file is part of pyTIDES (the ``exotides`` package).

pyTIDES is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option)
any later version.

pyTIDES is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
details.

You should have received a copy of the GNU General Public License along
with pyTIDES. If not, see <https://www.gnu.org/licenses/>.
"""

import math
import re

import numpy as np

from .core import HAS_GMPY2, _cos, _sin, gmpy2, vector_norm

_HARMONIC = re.compile(r"J([2-9]|[1-9][0-9]+)")  # J2, J3, ...


# ---------------------------------------------------------------------------
# Specification and parameter packing
# ---------------------------------------------------------------------------

def spin_axis(inclination=0.0, node=0.0):
    """
    Unit spin axis of a body whose equator has inclination ``inclination``
    and ascending node ``node`` (radians) in the integration frame -- the
    same convention as the orbital angular momentum of an orbit with those
    elements.
    """
    si = _sin(inclination)
    return (si * _sin(node), -si * _cos(node), _cos(inclination))


def normalize_oblateness(oblateness, n_bodies):
    """
    Validate a user-facing ``{body_idx: {"J2", "J3", ..., "radius", "axis"
    or "i"/"lan"}}`` specification and return it as a tuple of ``(idx,
    degrees, coefficients, R, (kx, ky, kz))`` sorted by body index, with the
    degrees in increasing order and unit axes (``gmpy2.mpfr`` if given so).
    """
    if not oblateness:
        raise ValueError("oblateness must name at least one oblate body")
    normalized = []
    for idx, spec in sorted(oblateness.items()):
        if not isinstance(idx, (int, np.integer)) or not 0 <= idx < n_bodies:
            raise ValueError(f"oblate body index {idx!r} is not one of the {n_bodies} bodies")
        harmonics = {int(key[1:]): value for key, value in spec.items() if _HARMONIC.fullmatch(key)}
        unknown = {key for key in spec if not _HARMONIC.fullmatch(key)} - {"radius", "axis", "i", "lan"}
        if unknown:
            raise ValueError(f"oblate body {idx}: unknown keys {sorted(unknown)}")
        if not harmonics or "radius" not in spec:
            raise ValueError(f"oblate body {idx}: 'radius' and at least one harmonic ('J2', 'J3', ...) are required")
        degrees = tuple(sorted(harmonics))
        radius = spec["radius"]
        if radius <= 0.0:
            raise ValueError(f"oblate body {idx}: radius must be positive")
        if "axis" in spec:
            if "i" in spec or "lan" in spec:
                raise ValueError(f"oblate body {idx}: give either 'axis' or 'i'/'lan', not both")
            axis = np.asarray(spec["axis"])
            is_mpfr = HAS_GMPY2 and any(isinstance(x, gmpy2.mpfr) for x in axis.flat)
            if not is_mpfr:
                axis = axis.astype(np.float64)
            norm = vector_norm(axis) if axis.shape == (3,) else 0.0
            if norm == 0.0:
                raise ValueError(f"oblate body {idx}: 'axis' must be a nonzero 3-vector")
            axis = tuple(x / norm if is_mpfr else float(x / norm) for x in axis)
        else:
            axis = spin_axis(spec.get("i", 0.0), spec.get("lan", 0.0))
        normalized.append((int(idx), degrees, tuple(harmonics[n] for n in degrees), radius, axis))
    return tuple(normalized)


def append_zonal_params(p_init, oblateness, n_bodies=None):
    """
    Return ``p_init`` extended with the block of every oblate body (see the
    module docstring for the layout). ``oblateness`` is either the
    user-facing dict or the output of ``normalize_oblateness``.
    ``n_bodies`` defaults to ``len(p_init) - 1``, i.e. ``p_init`` holding
    only ``[G, m0, ..., mN-1]``; pass it when ``p_init`` already ends with
    the speed of light (``exotides.relativity.append_pn_params``, which
    must come first).
    """
    if n_bodies is None:
        n_bodies = len(p_init) - 1
    if isinstance(oblateness, dict):
        oblateness = normalize_oblateness(oblateness, n_bodies)
    block = []
    for _, _, coefficients, radius, axis in oblateness:
        block += [*coefficients, radius, *axis]
    p_arr = np.asarray(p_init)
    dtype = object if p_arr.dtype == object else np.float64
    return np.array(list(p_init) + block, dtype=dtype)


def zonal_structure(oblate, n_bodies):
    """
    The part of the oblateness that is built into a generator: a tuple of
    ``(body index, degrees)``, sorted by body. ``oblate`` is an oblateness
    specification (dict) or a sequence whose items are body indices (J2
    only) or ``(body index, degrees)`` pairs, such as this function's own
    output.
    """
    if isinstance(oblate, dict):
        return tuple((idx, degrees) for idx, degrees, *_ in normalize_oblateness(oblate, n_bodies)) if oblate else ()
    structure = []
    for item in oblate:
        idx, degrees = (item, (2,)) if isinstance(item, (int, np.integer)) else item
        degrees = tuple(sorted(int(n) for n in degrees))
        if not degrees or degrees[0] < 2 or len(set(degrees)) != len(degrees):
            raise ValueError(f"oblate body {idx}: invalid harmonic degrees {degrees} (2 or more, each once)")
        structure.append((int(idx), degrees))
    structure = tuple(sorted(structure))
    indices = [idx for idx, _ in structure]
    if len(set(indices)) != len(indices) or not all(0 <= i < n_bodies for i in indices):
        raise ValueError(f"invalid oblate body indices {indices} for {n_bodies} bodies")
    return structure


def zonal_param_count(structure):
    """Number of parameters of the blocks of ``zonal_structure``'s output: J_n, R, kx, ky, kz per body."""
    return sum(len(degrees) + 4 for _, degrees in structure)


# ---------------------------------------------------------------------------
# Equations of motion
# ---------------------------------------------------------------------------

def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def add_zonal_accelerations(acc, sep, mu, p, base, structure):
    """
    Add the zonal field of every oblate body to the accelerations ``acc``
    (one 3-list per body, modified in place), for right-hand sides written
    for tracing by ``make_mincseries``. ``sep(i, j)`` returns ``(r_j - r_i,
    |r_j - r_i|^2)``, ``mu`` holds G*m of every body and the blocks of the
    bodies of ``structure`` (``zonal_structure``) start at ``p[base]``
    (module docstring).
    """
    n = len(acc)
    for o, degrees in structure:
        coefficients = dict(zip(degrees, (p[base + k] for k in range(len(degrees)))))
        base += len(degrees)
        radius, k = p[base], [p[base + 1], p[base + 2], p[base + 3]]
        base += 4
        for j in range(n):
            if j == o:
                continue
            dvec, rr = sep(o, j)
            inv_rr = 1.0 / rr
            z = radius * _dot(dvec, k) * inv_rr
            w = radius * radius * inv_rr
            # radial = sum_n J_n D_(n+1), axial = R sum_n J_n D_n.
            radial = axial = None
            previous, current = 1.0, 3.0 * z            # D_1, D_2
            for degree in range(2, degrees[-1] + 1):
                following = ((2 * degree + 1) * (z * current) - (degree + 1) * (w * previous)) / degree
                if degree in coefficients:
                    jn = coefficients[degree]
                    radial = jn * following if radial is None else radial + jn * following
                    axial = jn * current if axial is None else axial + jn * current
                previous, current = current, following
            axial = radius * axial
            r3inv = rr ** -1.5
            f = [r3inv * (radial * dvec[c] - axial * k[c]) for c in range(3)]
            acc[j] = [acc[j][c] + mu[o] * f[c] for c in range(3)]
            acc[o] = [acc[o][c] - mu[j] * f[c] for c in range(3)]


def zonal_rhs(t, y, p, oblate, relativity=None, pn_pairs=()):
    """
    Right-hand side of the N-body problem with oblate bodies, written for
    tracing by ``make_mincseries``. Bind before tracing: ``oblate`` (any
    form of ``zonal_structure``); ``relativity`` (None, "pn" or "eih"); and,
    for "pn", ``pn_pairs`` from ``exotides.relativity.pn_corrected_pairs``.
    ``y`` is ``[x, y, z, vx, vy, vz]`` per body and ``p`` follows the module
    docstring's layout. A particular case of ``exotides.forces.nbody_rhs``.
    """
    from .forces import nbody_rhs
    return nbody_rhs(t, y, p, relativity=relativity, oblate=oblate, pn_pairs=pn_pairs)


def make_zonal_mincseries(n_bodies, oblate, relativity=None):
    """
    TIDES-compatible Taylor-series generator for ``n_bodies`` bodies of
    which those of ``oblate`` (any form of ``zonal_structure``: an
    oblateness specification, or body indices for J2 only) are oblate, with
    Newtonian gravity (``relativity=None``) or one of the 1PN models of
    exotides/relativity.py (``"pn"`` or ``"eih"``). See the module docstring
    for the model and the parameter layout. Cached: the same arguments
    return the same function. Built by
    ``exotides.forces.make_nbody_mincseries``, which can also add other
    forces.

    With ``"pn"``, which body of each pair receives the correction depends
    on the masses, so the returned function reads them from ``p`` at every
    call and uses the generator traced for that choice.
    """
    from .forces import make_nbody_mincseries
    structure = zonal_structure(oblate, n_bodies)
    if not structure:
        raise ValueError(f"invalid oblate body indices {oblate!r} for {n_bodies} bodies")
    return make_nbody_mincseries(n_bodies, relativity=relativity, oblate=structure)


# ---------------------------------------------------------------------------
# Diagnostics and analytic references
# ---------------------------------------------------------------------------

def zonal_potential_energy(state, masses, G, oblateness):
    """
    Potential energy of the zonal terms, ``sum U_oj`` (module docstring), to
    be added to ``exotides.nbody.compute_energy``. ``state`` has shape
    (6*N,) or (steps, 6*N); the result is a scalar or an array of length
    steps.
    """
    state = np.asarray(state, dtype=np.float64)
    single = state.ndim == 1
    if single:
        state = state[np.newaxis, :]
    n_bodies = state.shape[1] // 6
    if isinstance(oblateness, dict):
        oblateness = normalize_oblateness(oblateness, n_bodies)
    energy = np.zeros(len(state))
    for o, degrees, coefficients, radius, axis in oblateness:
        # Legendre series sum_n J_n (R/r)^n P_n(s/r), with zeros for the degrees left out.
        jn = np.zeros(degrees[-1] + 1)
        jn[list(degrees)] = [float(value) for value in coefficients]
        k = np.asarray(axis, dtype=np.float64)
        for j in range(n_bodies):
            if j == o:
                continue
            d = state[:, 6 * j:6 * j + 3] - state[:, 6 * o:6 * o + 3]
            r = np.sqrt(np.einsum("ij,ij->i", d, d))
            scaled = jn[:, None] * (float(radius) / r) ** np.arange(len(jn))[:, None]
            series = np.polynomial.legendre.legval(d @ k / r, scaled, tensor=False)
            energy += G * masses[o] * masses[j] / r * series
    return energy[0] if single else energy


def j2_secular_rates(mu, a, e, inclination, j2, radius):
    """
    First-order secular rates (rad per unit time) due to J2 of the node and
    of the argument of pericentre of an orbit around an oblate body, with
    the inclination measured from its equator:

        dOmega/dt = -(3/2) n J2 (R/p)^2 cos i
        domega/dt =  (3/4) n J2 (R/p)^2 (5 cos^2 i - 1)

    with n = sqrt(mu/a^3), p = a (1 - e^2) and mu = G (m_oblate + m_orbiter).
    """
    n = math.sqrt(mu / a ** 3)
    factor = n * j2 * (radius / (a * (1.0 - e * e))) ** 2
    cos_i = math.cos(inclination)
    return -1.5 * factor * cos_i, 0.75 * factor * (5.0 * cos_i * cos_i - 1.0)
