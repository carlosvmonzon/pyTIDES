"""
exotides/relativity.py

First post-Newtonian (1PN) relativistic dynamics for the TIDES N-body
package, with two models:

1. ``physics="pn"``: a pairwise "dominant mass" correction, added to the
   hand-written Newtonian generator (``exotides.nbody.nbody_pn_mincseries``).
   Fast, and accurate when every relevant pair has a dominant mass.
2. ``physics="eih"``: the full 1PN Einstein-Infeld-Hoffmann equations
   (``eih_mincseries`` below), valid for any mass ratio but slower.

Both use the same parameter layout (see the end of this docstring), built by
``append_pn_params``. Both are also available as acceleration functions
for right-hand sides traced by exotides.generic.make_mincseries
(``eih_accelerations``, ``pn_pairwise_accelerations``), which is how
exotides/zonal.py adds oblate bodies to either of them.

Pairwise "dominant mass" correction
-----------------------------------
Simplified "dominant mass" 1PN acceleration (Anderson et al. 1975; the same
approximation used by, e.g., REBOUNDx's basic ``gr`` module): for each pair
of bodies, the lighter body's acceleration gets an extra correction treating
the heavier body as an (approximately fixed) point-mass source of parameter
GM = G*M (when the two masses are equal, both bodies receive it):

    a_PN = (GM / c^2) * [ (4*GM/r - v^2) * r_vec / r^3 + 4*(v.r_vec)/r^3 * v ]

with ``r_vec``/``v`` the light body's position/velocity *relative to the
source*, and ``r = |r_vec|``. This is not a full cross-coupled
Einstein-Infeld-Hoffmann treatment (no genuine three-body PN cross terms) --
it is the standard reduced two-body-per-pair approximation used throughout
the exoplanet-dynamics literature for hierarchical systems, appropriate when
each pair's mass ratio is not close to 1 (a real hierarchical star/planet/
moon system, not a comparable-mass cluster). For comparable masses, use the
full EIH equations below instead.

Full Einstein-Infeld-Hoffmann equations
---------------------------------------
The EIH equations (Einstein, Infeld & Hoffmann 1938), in the harmonic-gauge
form with PPN parameters beta = gamma = 1 used for the JPL ephemerides
(Newhall, Standish & Williams 1983). With mu_j = G m_j, r_ij = |r_j - r_i|
and a_j the Newtonian acceleration of body j:

    a_i = sum_{j != i} mu_j (r_j - r_i) / r_ij^3 * [ 1
              - (4/c^2) sum_{l != i} mu_l / r_il - (1/c^2) sum_{k != j} mu_k / r_jk
              + (v_i^2 + 2 v_j^2 - 4 v_i.v_j) / c^2
              - (3/(2c^2)) ((r_i - r_j).v_j / r_ij)^2
              + (1/(2c^2)) (r_j - r_i).a_j ]
        + (1/c^2) sum_{j != i} mu_j / r_ij^3 [(r_i - r_j).(4 v_i - 3 v_j)] (v_i - v_j)
        + (7/(2c^2)) sum_{j != i} mu_j a_j / r_ij

They treat every body consistently, including pairs of comparable mass and
the cross terms involving third bodies. Their Taylor series generator is
built automatically by exotides.generic.make_mincseries (one generator per
number of bodies, cached) rather than written by hand.

Parameter layout
----------------
The speed of light ``c`` is appended to the parameter vector after the usual
N-body parameters, as one extra trailing value:

    p = [G, m0, ..., mN-1, c]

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
import warnings

import numpy as np

from .generic import make_mincseries


PN_PARAM_COUNT = 1

# Heuristic heavier-to-lighter mass-ratio thresholds used by
# pn_pair_quality/warn_pn_quality below -- not a rigorously derived error
# bound, just a practical rule of thumb for how far a pair is from the
# extreme-mass-ratio limit the "dominant mass" approximation assumes.
PN_QUALITY_RATIO_GOOD = 10.0
PN_QUALITY_RATIO_FAIR = 3.0


def append_pn_params(p_init, c):
    """Return a parameter vector extended with the speed of light ``c``."""
    p_arr = np.asarray(p_init)
    dtype = object if p_arr.dtype == object else np.float64
    return np.array(list(p_init) + [c], dtype=dtype)


def has_pn_params(p, n_bodies):
    """Whether *p* contains the trailing speed-of-light parameter."""
    return len(p) >= 1 + n_bodies + PN_PARAM_COUNT


def pn_speed_of_light(p, n_bodies):
    """Read back the speed-of-light parameter appended by ``append_pn_params``."""
    return p[1 + n_bodies]


def gr_precession_rate_per_orbit(G, M, a, e, c):
    """
    Textbook (leading-order) general-relativistic apsidal precession rate,
    in radians per orbit, for a test mass on an orbit of semi-major axis
    ``a`` and eccentricity ``e`` around a dominant mass ``M``:

        delta_omega_per_orbit = 6*pi*G*M / (c^2 * a * (1 - e^2))

    This is the analytic reference the pairwise 1PN correction above
    (``nbody_pn_mincseries``) is expected to reproduce numerically -- see
    ``tests/physics/test_relativity.py``.
    """
    return 6.0 * math.pi * G * M / (c ** 2 * a * (1.0 - e ** 2))


def pn_pair_quality(m_a, m_b):
    """
    Heuristic quality label -- ``"good"``, ``"fair"``, or ``"poor"`` -- for
    the pairwise "dominant mass" 1PN approximation (module docstring above)
    applied to one pair of masses.

    The approximation replaces a pair's *mutual* two-body 1PN dynamics with
    a test body orbiting a fixed point-mass source, which is only exact in
    the limit of an extreme mass ratio (Anderson et al. 1975). The heavier-
    to-lighter mass ratio is used here as a proxy for how far a pair is from
    that limit:

        ratio >= 10        -> "good"  (e.g. star-planet, planet-moon)
        3 <= ratio < 10     -> "fair"
        ratio < 3           -> "poor"  (comparable masses, e.g. an
                                         equal-mass binary star)
    """
    lo, hi = sorted((abs(m_a), abs(m_b)))
    if lo == 0.0:
        return "good"
    ratio = hi / lo
    if ratio >= PN_QUALITY_RATIO_GOOD:
        return "good"
    if ratio >= PN_QUALITY_RATIO_FAIR:
        return "fair"
    return "poor"


def warn_pn_quality(masses, names=None, system_label=None, stacklevel=2):
    """
    Warn about the expected quality of the pairwise "dominant mass" 1PN
    correction for a set of masses -- one check per *interacting* pair, not
    just parent-child edges in a hierarchy template, since
    ``nbody_pn_mincseries`` applies the correction between every pair of
    bodies.

    Silent when every pair is ``"good"`` (see ``pn_pair_quality``).
    Otherwise raises one ``UserWarning`` naming the worst-quality pair(s)
    found. ``names`` labels bodies by name instead of positional index when
    given (e.g. a hierarchy template's body names). ``system_label`` names
    the system itself in the message (e.g. a hierarchy template key) --
    without it, otherwise-identical warnings from different systems (same
    masses, no ``names``) collapse into a single displayed message in
    pytest's warning summary, making it look like only one system warned.
    """
    rank = {"good": 0, "fair": 1, "poor": 2}
    worst = "good"
    worst_pairs = []
    n = len(masses)
    for j in range(n):
        for k in range(j + 1, n):
            quality = pn_pair_quality(masses[j], masses[k])
            if rank[quality] > rank[worst]:
                worst = quality
                worst_pairs = []
            if quality == worst and quality != "good":
                label_j = names[j] if names is not None else f"body {j}"
                label_k = names[k] if names is not None else f"body {k}"
                worst_pairs.append(f"{label_j}-{label_k}")

    if worst == "good":
        return

    pairs_str = ", ".join(worst_pairs)
    system_str = f"'{system_label}' system" if system_label is not None else "this system"
    warnings.warn(
        f"1PN 'dominant mass' approximation quality is '{worst}' for {system_str} "
        f"(pair(s): {pairs_str}) -- it reduces each pair's mutual two-body 1PN "
        "dynamics to a test body orbiting a fixed point-mass source, which "
        "degrades as that pair's mass ratio approaches 1; see "
        "exotides/relativity.py and exotides.relativity.pn_pair_quality.",
        stacklevel=stacklevel,
    )

# ---------------------------------------------------------------------------
# Full 1PN: Einstein-Infeld-Hoffmann equations
# ---------------------------------------------------------------------------

def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def eih_rhs(t, y, p):
    """
    Right-hand side of the EIH equations, written for tracing by
    ``make_mincseries``: ``y`` is ``[x, y, z, vx, vy, vz]`` per body and
    ``p = [G, m0, ..., mN-1, c]``.
    """
    n = len(y) // 6
    G = p[0]
    mu = [G * p[1 + j] for j in range(n)]
    inv_c2 = 1.0 / (p[1 + n] * p[1 + n])
    pos = [[y[6 * i + c] for c in range(3)] for i in range(n)]
    vel = [[y[6 * i + 3 + c] for c in range(3)] for i in range(n)]
    derivatives = []
    for i, a in enumerate(eih_accelerations(pos, vel, mu, inv_c2)):
        derivatives += vel[i] + a
    return derivatives


def eih_accelerations(pos, vel, mu, inv_c2, separations=None, newtonian=True):
    """
    EIH accelerations (Newtonian plus 1PN, one 3-list per body; see the
    module docstring) for right-hand sides written for tracing by
    ``make_mincseries``: ``pos``/``vel`` are lists of 3-lists, ``mu`` holds
    G*m of every body and ``inv_c2`` is 1/c^2. Also used by exotides/zonal.py
    to add oblate bodies to the EIH equations.

    ``separations[(i, j)] = x_j - x_i`` (i < j), when given, replaces the
    differences of ``pos`` (which may then be None; the equations depend on
    positions only through them). With ``newtonian=False`` only the 1PN
    terms are returned, for coordinates that treat the Newtonian part on
    their own (hierarchical Jacobi coordinates).
    """
    n = len(mu)

    # Pair quantities, stored for i < j: d = r_j - r_i, 1/r and 1/r^3.
    d, rinv, r3inv = {}, {}, {}
    for i in range(n):
        for j in range(i + 1, n):
            if separations is None:
                dij = [pos[j][c] - pos[i][c] for c in range(3)]
            else:
                dij = separations[i, j]
            r2 = _dot(dij, dij)
            d[i, j] = dij
            rinv[i, j] = r2 ** -0.5
            r3inv[i, j] = r2 ** -1.5

    def sep(i, j):
        """(r_j - r_i, 1/r_ij, 1/r_ij^3) for any ordered pair."""
        if i < j:
            return d[i, j], rinv[i, j], r3inv[i, j]
        return [-x for x in d[j, i]], rinv[j, i], r3inv[j, i]

    # Newtonian accelerations, potentials U_i = sum_l mu_l / r_il and v_i^2.
    acc_n = []
    for i in range(n):
        a = [0.0, 0.0, 0.0]
        for j in range(n):
            if j != i:
                dij, _, r3 = sep(i, j)
                a = [a[c] + mu[j] * dij[c] * r3 for c in range(3)]
        acc_n.append(a)
    potential = [sum(mu[j] * sep(i, j)[1] for j in range(n) if j != i) for i in range(n)]
    v2 = [_dot(vel[i], vel[i]) for i in range(n)]

    accelerations = []
    for i in range(n):
        a = [0.0, 0.0, 0.0]
        for j in range(n):
            if j == i:
                continue
            dij, r1, r3 = sep(i, j)
            dv_j = _dot(dij, vel[j])
            correction = inv_c2 * (
                -4.0 * potential[i] - potential[j]
                + v2[i] + 2.0 * v2[j] - 4.0 * _dot(vel[i], vel[j])
                - 1.5 * dv_j * dv_j * r1 * r1
                + 0.5 * _dot(dij, acc_n[j])
            )
            bracket = 1.0 + correction if newtonian else correction
            # (r_i - r_j).(4 v_i - 3 v_j) = -d.(4 v_i - 3 v_j)
            w = [4.0 * vel[i][c] - 3.0 * vel[j][c] for c in range(3)]
            velocity_term = -inv_c2 * mu[j] * r3 * _dot(dij, w)
            for c in range(3):
                a[c] = (a[c]
                        + mu[j] * dij[c] * r3 * bracket
                        + velocity_term * (vel[i][c] - vel[j][c])
                        + 3.5 * inv_c2 * mu[j] * r1 * acc_n[j][c])
        accelerations.append(a)
    return accelerations


# Generated EIH series functions, one per number of bodies.
_EIH_GENERATORS = {}


def eih_mincseries(t, v, p, XVAR, ORDER, MO):
    """
    TIDES-compatible Taylor-series generator for the EIH equations (see the
    module docstring). Parameter layout ``p = [G, m0, ..., mN-1, c]``.
    """
    return _eih_generator(p)(t, v, p, XVAR, ORDER, MO)


def _eih_generator(p):
    n = len(p) - 2
    generator = _EIH_GENERATORS.get(n)
    if generator is None:
        generator = make_mincseries(eih_rhs, nvar=6 * n, npar=n + 2)
        _EIH_GENERATORS[n] = generator
    return generator


eih_mincseries.generator_for = _eih_generator      # for TidesSolver(precision="dd")


# ---------------------------------------------------------------------------
# Pairwise correction written for tracing
# ---------------------------------------------------------------------------
# The same "dominant mass" correction as nbody_pn_mincseries, for right-hand
# sides built with make_mincseries that add other terms to it (oblate
# bodies, exotides/zonal.py). nbody_pn_mincseries remains the path used when
# nothing else is added (equally fast for two bodies, up to ~1.5x faster
# for five). tests/physics/test_zonal.py keeps the two in agreement (J2 = 0).

def pn_corrected_pairs(masses):
    """
    ``(body, source)`` index pairs that receive the pairwise correction: the
    lighter body of every pair, with the heavier one as the source (both
    ways for equal masses) -- the rule of ``nbody_pn_mincseries``. Depends
    on the masses, so a traced right-hand side takes it as a fixed argument.
    """
    n = len(masses)
    return tuple((i, j) for i in range(n) for j in range(n) if i != j and masses[i] <= masses[j])


def _relative(table, values, i, j):
    """``values[i] - values[j]`` from ``table[(a, b)] = values[b] - values[a]`` (a < b), or directly."""
    if table is None:
        return [values[i][c] - values[j][c] for c in range(3)]
    if i < j:
        return [-x for x in table[i, j]]
    return list(table[j, i])


def pn_pairwise_accelerations(pos, vel, mu, inv_c2, pairs, separations=None, velocity_differences=None):
    """
    1PN corrections alone (to be added to the Newtonian accelerations), one
    3-list per body, for right-hand sides written for tracing by
    ``make_mincseries``. ``pairs`` comes from ``pn_corrected_pairs``; for a
    pair (i, j), with r and v the position and velocity of i relative to j,

        a_i += (mu_j / c^2) [ (4 mu_j / r - v^2) r / r^3 + 4 (v.r) / r^3 v ].

    ``separations[(a, b)] = x_b - x_a`` and ``velocity_differences[(a, b)] =
    v_b - v_a`` (a < b), when given, replace the differences of ``pos`` and
    ``vel`` (which may then be None): hierarchical Jacobi coordinates supply
    them without subtracting large barycentric vectors.
    """
    acc = [[0.0, 0.0, 0.0] for _ in mu]
    for i, j in pairs:
        r = _relative(separations, pos, i, j)
        v = _relative(velocity_differences, vel, i, j)
        r2 = _dot(r, r)
        r3inv = r2 ** -1.5
        radial = (4.0 * mu[j] * r2 ** -0.5 - _dot(v, v)) * r3inv
        along_v = 4.0 * _dot(v, r) * r3inv
        scale = inv_c2 * mu[j]
        acc[i] = [acc[i][c] + scale * (radial * r[c] + along_v * v[c]) for c in range(3)]
    return acc
