"""
exotides/forces.py

N-body equations of motion assembled from parts: point-mass gravity
(Newtonian, pairwise 1PN or EIH, exotides/relativity.py), oblate bodies
(exotides/zonal.py) and any number of user-defined forces, with one Taylor
series generator built automatically for the combination.

A user force is an ordinary Python function of the positions and velocities
that returns one acceleration 3-vector per body; it is traced together with
the rest of the right-hand side (exotides/generic/tracing.py), so its Taylor
recurrences are derived automatically, in double precision (compiled with
Numba, exotides/generic/_fast_tape.py) and in arbitrary precision. For example, a
drag on body 1 relative to body 0 with a rate ``gamma`` given as a
parameter::

    from exotides.forces import Force

    def drag(t, pos, vel, mu, q):
        gamma = q[0]
        acc = [[0.0, 0.0, 0.0] for _ in pos]
        acc[1] = [-gamma * (vel[1][c] - vel[0][c]) for c in range(3)]
        return acc

    forces = [Force(drag, params=[1e-4], name="drag")]
    HierarchicalSystemTemplates.solve_nbody("star_planet", [1.0, 1e-3], forces=forces, ...)

The function receives the time ``t``, ``pos``/``vel`` (lists of 3-lists, one
per body), ``mu`` (G times each mass) and ``q``, the force's own parameters
(read from the parameter vector, so they can be changed without tracing
again). It may use ``+ - * / **``, ``exotides.generic.tracing.sin``/``cos``/``exp``/
``log``/``sqrt`` (or NumPy's) and plain numbers, but no ``if`` on the state
(see exotides/generic/tracing.py). Returning ``0.0`` for a component is allowed.

The same equations can be integrated in hierarchical Jacobi coordinates
(``make_nbody_mincseries(..., orbits=...)``, ``jacobi_nbody_rhs``; see
exotides/jacobi.py), where the user forces receive the same barycentric
``pos``/``vel``, rebuilt from the Jacobi vectors.

Parameter layout
----------------
    p = [G, m0, ..., mN-1, (c,) (zonal blocks,) params of force 1, params of force 2, ...]

``append_force_params`` appends the force block.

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

import numpy as np

from ._fast_nbody import check_core
from .generic import make_mincseries
from .jacobi import jacobi_matrices
from .relativity import PN_PARAM_COUNT, eih_accelerations, pn_corrected_pairs, pn_pairwise_accelerations
from .zonal import add_zonal_accelerations, zonal_param_count, zonal_structure

RELATIVITY_MODELS = (None, "pn", "eih")


class Force:
    """
    A user-defined acceleration term for the N-body equations (module
    docstring).

    Parameters
    ----------
    function : callable
        ``function(t, pos, vel, mu, q)`` returning one acceleration 3-list
        per body.
    params : sequence of numbers
        The force's parameters, passed to ``function`` as ``q`` and stored in
        the parameter vector (``append_force_params``).
    name : str, optional
        Label for messages.
    """

    def __init__(self, function, params=(), name=None):
        if not callable(function):
            raise TypeError("Force needs a callable function(t, pos, vel, mu, q)")
        self.function = function
        self.params = tuple(params)
        self.name = name or getattr(function, "__name__", "force")

    @property
    def n_params(self):
        return len(self.params)

    def __repr__(self):
        return f"Force({self.name!r}, params={list(self.params)})"


def append_force_params(p_init, forces):
    """Return ``p_init`` extended with the parameters of every force, in order."""
    block = [value for force in forces for value in force.params]
    p_arr = np.asarray(p_init)
    dtype = object if p_arr.dtype == object else np.float64
    return np.array(list(p_init) + block, dtype=dtype)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def nbody_accelerations(t, pos, vel, mu, p, relativity=None, oblate=(), pn_pairs=(), forces=(),
                        separations=None, velocity_differences=None, newtonian=True):
    """
    Accelerations of the bodies (one 3-list each) with the parts of the
    module docstring, for right-hand sides written for tracing.

    ``separations[(i, j)] = x_j - x_i`` and ``velocity_differences[(i, j)] =
    v_j - v_i`` (i < j), when given, are used instead of differences of
    ``pos`` and ``vel``; then ``pos`` is only needed by user forces and
    ``vel`` by the relativistic terms and user forces (None otherwise). With
    ``newtonian=False`` the point-mass Newtonian part is left out and only
    the 1PN, zonal and user-force terms are returned (hierarchical Jacobi
    coordinates add the Newtonian part pair by pair on their own).
    """
    n = len(mu)
    external = separations is not None
    if external:
        d = separations
    else:
        # Pair separations d = r_j - r_i, stored for i < j.
        d = {(i, j): [pos[j][c] - pos[i][c] for c in range(3)] for i in range(n) for j in range(i + 1, n)}
    r2 = {pair: _dot(dij, dij) for pair, dij in d.items()}

    def sep(i, j):
        """(r_j - r_i, r_ij^2) for any ordered pair."""
        if i < j:
            return d[i, j], r2[i, j]
        return [-x for x in d[j, i]], r2[j, i]

    base = 1 + n
    if relativity is not None:
        inv_c2 = 1.0 / (p[base] * p[base])
        base += PN_PARAM_COUNT

    if relativity == "eih":
        acc = eih_accelerations(pos, vel, mu, inv_c2, separations=d if external else None, newtonian=newtonian)
    else:
        acc = [[0.0, 0.0, 0.0] for _ in range(n)]
        if newtonian:
            # Point-mass Newtonian accelerations: d r^-3 once per pair,
            # added to both bodies.
            for i in range(n):
                for j in range(i + 1, n):
                    r3inv = r2[i, j] ** -1.5
                    q = [d[i, j][c] * r3inv for c in range(3)]
                    acc[i] = [acc[i][c] + mu[j] * q[c] for c in range(3)]
                    acc[j] = [acc[j][c] - mu[i] * q[c] for c in range(3)]
        if relativity == "pn":
            correction = pn_pairwise_accelerations(pos, vel, mu, inv_c2, pn_pairs,
                                                   separations=d if external else None,
                                                   velocity_differences=velocity_differences)
            acc = [[acc[i][c] + correction[i][c] for c in range(3)] for i in range(n)]

    if oblate:
        structure = zonal_structure(oblate, n)
        add_zonal_accelerations(acc, sep, mu, p, base, structure)
        base += zonal_param_count(structure)

    for force in forces:
        q = [p[base + k] for k in range(force.n_params)]
        extra = force.function(t, pos, vel, mu, q)
        if len(extra) != n:
            raise ValueError(f"force {force.name!r} returned {len(extra)} accelerations for {n} bodies")
        for i in range(n):
            if len(extra[i]) != 3:
                raise ValueError(f"force {force.name!r}: acceleration of body {i} is not a 3-vector")
            acc[i] = [acc[i][c] + extra[i][c] for c in range(3)]
        base += force.n_params
    return acc


def nbody_rhs(t, y, p, relativity=None, oblate=(), pn_pairs=(), forces=()):
    """
    Right-hand side of the N-body problem with the parts of the module
    docstring, written for tracing by ``make_mincseries``. ``oblate`` holds
    the oblate bodies (``exotides.zonal.zonal_structure``), ``pn_pairs`` (for ``relativity="pn"``)
    comes from ``exotides.relativity.pn_corrected_pairs`` and ``forces`` is
    a sequence of ``Force``. ``y`` is ``[x, y, z, vx, vy, vz]`` per body and
    ``p`` follows the module docstring's layout.
    """
    n = len(y) // 6
    G = p[0]
    mu = [G * p[1 + j] for j in range(n)]
    pos = [[y[6 * i + c] for c in range(3)] for i in range(n)]
    vel = [[y[6 * i + 3 + c] for c in range(3)] for i in range(n)]
    acc = nbody_accelerations(t, pos, vel, mu, p, relativity, oblate, pn_pairs, forces)
    derivatives = []
    for i in range(n):
        derivatives += vel[i] + acc[i]
    return derivatives


def _combine(coefficients, vectors):
    """sum_k coefficients[k] vectors[k] (3-lists), skipping structural zeros and multiplications by +-1."""
    out = None
    for coef, vec in zip(coefficients, vectors):
        if isinstance(coef, int):
            if coef == 0:
                continue
            term = vec if coef == 1 else [-x for x in vec]
        else:
            term = [coef * x for x in vec]
        out = term if out is None else [out[c] + term[c] for c in range(3)]
    return out if out is not None else [0.0, 0.0, 0.0]


def jacobi_nbody_rhs(t, y, p, orbits, relativity=None, oblate=(), pn_pairs=(), forces=()):
    """
    ``nbody_rhs`` in the hierarchical Jacobi coordinates of ``orbits``
    (exotides/jacobi.py): ``y`` holds the barycentre and the Jacobi vectors
    (position, velocity), ``p`` the usual parameters. The transformation is
    built from the masses in ``p`` (so at the working precision), the pair
    separations are combinations of Jacobi vectors (no subtraction of large
    barycentric positions), the Newtonian part is applied pair by pair with
    exact zeros, as in ``make_jacobi_mincseries``, and the 1PN, zonal and user
    force terms are computed for the bodies (from the same separations;
    barycentric velocities, and positions for user forces, are rebuilt
    from the Jacobi vectors) and mapped to the Jacobi vectors, barycentre
    included.
    """
    n = len(y) // 6
    G = p[0]
    masses = [p[1 + b] for b in range(n)]
    mu = [G * m for m in masses]
    A, Ainv, D, pairs, side = jacobi_matrices(masses, orbits)
    W = [[y[6 * k + c] for c in range(3)] for k in range(n)]
    Wd = [[y[6 * k + 3 + c] for c in range(3)] for k in range(n)]

    d = {pair: _combine(D[pr], W) for pr, pair in enumerate(pairs)}
    acc = [[0.0, 0.0, 0.0] for _ in range(n)]
    for (i, j), dij in d.items():
        # d r^-3 once per pair (series products), then scaled by the
        # constant coefficient of every orbit it acts on.
        r3inv = _dot(dij, dij) ** -1.5
        q = [dij[c] * r3inv for c in range(3)]
        for k in range(1, n):
            if side.get((k, i)) == side.get((k, j)):
                continue            # exactly zero: both bodies on the same side of orbit k
            coef = G * (A[k][i] * masses[j] - A[k][j] * masses[i])
            acc[k] = [acc[k][c] + coef * q[c] for c in range(3)]

    if relativity is not None or oblate or forces:
        dv = ({pair: _combine(D[pr], Wd) for pr, pair in enumerate(pairs)}
              if relativity == "pn" else None)
        vel = [_combine(Ainv[b], Wd) for b in range(n)] if (relativity == "eih" or forces) else None
        pos = [_combine(Ainv[b], W) for b in range(n)] if forces else None
        extra = nbody_accelerations(t, pos, vel, mu, p, relativity, oblate, pn_pairs, forces,
                                    separations=d, velocity_differences=dv, newtonian=False)
        for k in range(n):
            mapped = _combine(A[k], extra)
            acc[k] = [acc[k][c] + mapped[c] for c in range(3)]

    derivatives = []
    for k in range(n):
        derivatives += Wd[k] + acc[k]
    return derivatives


def _nbody_parts(n_bodies, relativity, oblate, forces):
    """The validated ``(oblate, forces, npar)`` of an N-body problem."""
    if relativity not in RELATIVITY_MODELS:
        raise ValueError(f"relativity must be one of {RELATIVITY_MODELS}, got {relativity!r}")
    structure = zonal_structure(oblate, n_bodies)
    forces = tuple(forces)
    if not all(isinstance(f, Force) for f in forces):
        raise TypeError("forces must be exotides.forces.Force instances")
    npar = (1 + n_bodies + (PN_PARAM_COUNT if relativity else 0) + zonal_param_count(structure)
            + sum(f.n_params for f in forces))
    return structure, forces, npar


def make_nbody_rhs(n_bodies, relativity=None, oblate=(), forces=(), masses=None):
    """
    ``(rhs, nvar, npar)`` of the N-body problem of ``make_nbody_mincseries``
    (same arguments and parameter vector), for systems that add equations of
    their own to it. ``"pn"`` needs the ``masses``, to choose the body of
    each pair that receives the correction.
    """
    oblate, forces, npar = _nbody_parts(n_bodies, relativity, oblate, forces)
    if relativity == "pn" and masses is None:
        raise ValueError("relativity='pn' needs the masses (to choose the corrected pairs)")
    pn_pairs = pn_corrected_pairs(list(masses)) if relativity == "pn" else ()
    return lambda t, y, p: nbody_rhs(t, y, p, relativity, oblate, pn_pairs, forces), 6 * n_bodies, npar


# Traced generators, keyed by (n_bodies, relativity, oblate structure, forces,
# pairwise-1PN pairs), and the functions handed to callers (without pairs).
_GENERATORS = {}
_SERIES = {}


def make_nbody_mincseries(n_bodies, relativity=None, oblate=(), forces=(), use_numba=None, orbits=None):
    """
    TIDES-compatible Taylor-series generator for ``n_bodies`` bodies with
    point-mass gravity (``relativity``: None for Newtonian, ``"pn"`` or
    ``"eih"``), the bodies ``oblate`` (body indices for J2 only, or an
    oblateness specification; ``exotides.zonal.zonal_structure``) and the user ``forces`` (``Force``), traced together (module docstring for
    the parameter layout). Cached on the arguments (forces by identity).

    With ``orbits`` (``JacobiTransform.orbits``, or ``orbits_from_tree``)
    the state is in those hierarchical Jacobi coordinates
    (``jacobi_nbody_rhs``), with the same parameters; convert with
    ``JacobiTransform.to_jacobi``/``to_barycentric``.

    With ``"pn"``, which body of each pair receives the correction depends
    on the masses, so the returned function reads them from ``p`` at every
    call and uses the generator traced for that choice.

    ``use_numba`` as in ``exotides.generic.make_mincseries``.
    """
    check_core(use_numba)
    oblate, forces, npar = _nbody_parts(n_bodies, relativity, oblate, forces)
    if orbits is not None:
        orbits = tuple((tuple(i), tuple(o)) for i, o in orbits)
        if len(orbits) != n_bodies - 1:
            raise ValueError(f"{n_bodies} bodies need {n_bodies - 1} orbits, got {len(orbits)}")
    key = (n_bodies, relativity, oblate, tuple(id(f) for f in forces), use_numba, orbits)
    if key in _SERIES:
        return _SERIES[key][0]

    nvar = 6 * n_bodies

    def rhs(pn_pairs):
        if orbits is None:
            return lambda t, y, p: nbody_rhs(t, y, p, relativity, oblate, pn_pairs, forces)
        return lambda t, y, p: jacobi_nbody_rhs(t, y, p, orbits, relativity, oblate, pn_pairs, forces)

    def traced(pn_pairs):
        generator = _GENERATORS.get(key + (pn_pairs,))
        if generator is None:
            generator = make_mincseries(rhs(pn_pairs), nvar=nvar, npar=npar, use_numba=use_numba)
            _GENERATORS[key + (pn_pairs,)] = generator
        return generator

    if relativity == "pn":
        def mincseries(t, v, p, XVAR, ORDER, MO):
            pairs = pn_corrected_pairs([p[1 + j] for j in range(n_bodies)])
            return traced(pairs)(t, v, p, XVAR, ORDER, MO)
        mincseries.nvar, mincseries.npar = nvar, npar
        # The traced generator for the masses in p (TidesSolver with precision="dd").
        mincseries.generator_for = lambda p: traced(pn_corrected_pairs([p[1 + j] for j in range(n_bodies)]))
    else:
        mincseries = traced(())
    # Keep the forces alive with the cache entry, so that their ids stay
    # unique for as long as the key is in use.
    _SERIES[key] = (mincseries, forces)
    return mincseries


# ---------------------------------------------------------------------------
# Ready-made forces
# ---------------------------------------------------------------------------

def linear_drag(body, reference, gamma):
    """
    ``Force`` decelerating ``body`` relative to ``reference``:
    ``a = -gamma (v_body - v_reference)`` (no reaction on the reference). For
    a circular orbit around a dominant reference mass the semi-major axis
    then decays as ``a(t) = a0 exp(-2 gamma t)`` while ``gamma`` is much
    smaller than the orbital frequency. ``gamma`` is the force's parameter.
    """
    def drag(t, pos, vel, mu, q):
        acc = [[0.0, 0.0, 0.0] for _ in pos]
        acc[body] = [-q[0] * (vel[body][c] - vel[reference][c]) for c in range(3)]
        return acc

    return Force(drag, params=[gamma], name=f"linear_drag({body}->{reference})")

def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def lense_thirring(body, spin, speed_of_light):
    """
    ``Force`` with the leading spin-orbit (Lense-Thirring, frame-dragging)
    terms of the rotation of ``body``, of order 1/c^2, to be added to any
    ``physics`` (normally ``"eih"``, which is for non-rotating bodies).

    Parameters
    ----------
    body : int
        The rotating body. For several, pass one force for each.
    spin : sequence of 3 numbers
        Its spin angular momentum **per unit mass**, s = S/m, in the
        integration frame: k R^2 omega along the rotation axis, with k the
        moment of inertia over m R^2 (``exotides.zonal.spin_axis`` gives the
        axis from an equator's inclination and node).
    speed_of_light : number
        In the units of everything else; the same as in ``solve_nbody``.

    With d = r_j - r_o, w = v_j - v_o and o the rotating body, every other
    body j gets

        a_j = (2 G m_o / (c^2 r^3)) [w x s + 3 (d.s) (d x w) / r^2],

    and the rotating body the reaction

        a_o = (G m_j / (c^2 r^3)) [3 w x s + (3 (d.w) (s x d) - 6 (d.(w x s)) d) / r^2],

    which makes the pair right for comparable masses: the node precesses at
    2 G S / (c^2 a^3 (1 - e^2)^(3/2)) (1 + 3 m_j / (4 m_o)) (Barker &
    O'Connell 1975). The positions are those of the covariant spin
    supplementary condition. ``sum_i m_i v_i - sum_j G m_o m_j (s x d) /
    (c^2 r^3)`` is conserved, instead of the plain linear momentum.

    The spin is fixed, as the axes of exotides/zonal.py: its own precession
    (geodetic, and by the torque on the bulge) is not followed. Spin-spin
    terms are neglected. The force's parameters are ``[c, sx, sy, sz]``.
    """
    spin = tuple(spin)
    if len(spin) != 3:
        raise ValueError("spin must be a 3-vector (angular momentum per unit mass)")
    if not speed_of_light > 0:
        raise ValueError("speed_of_light must be positive")

    def frame_dragging(t, pos, vel, mu, q):
        inv_c2 = 1.0 / (q[0] * q[0])
        s = [q[1], q[2], q[3]]
        acc = [[0.0, 0.0, 0.0] for _ in pos]
        for j in range(len(pos)):
            if j == body:
                continue
            d = [pos[j][c] - pos[body][c] for c in range(3)]
            w = [vel[j][c] - vel[body][c] for c in range(3)]
            r2 = _dot(d, d)
            r3inv = r2 ** -1.5
            ws, dw, sd = _cross(w, s), _cross(d, w), _cross(s, d)
            along = 3.0 * _dot(d, s) / r2
            on_j = 2.0 * mu[body] * inv_c2 * r3inv
            acc[j] = [on_j * (ws[c] + along * dw[c]) for c in range(3)]
            radial, transverse = 6.0 * _dot(d, ws) / r2, 3.0 * _dot(d, w) / r2
            on_body = mu[j] * inv_c2 * r3inv
            acc[body] = [acc[body][c] + on_body * (3.0 * ws[c] + transverse * sd[c] - radial * d[c])
                         for c in range(3)]
        return acc

    return Force(frame_dragging, params=[speed_of_light, *spin], name=f"lense_thirring({body})")
