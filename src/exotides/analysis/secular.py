"""
exotides/analysis/secular.py

Averaged (secular) equations of hierarchical systems. ``SecularHierarchy``
averages the interaction over every orbit of any hierarchy of N bodies,
``SecularTriple`` is the case of three bodies, and ``SinglyAveragedTriple``
averages a triple over its inner orbit only.

The hierarchy is a binary tree of N - 1 orbits, each joining an inner and an
outer subsystem (exotides/jacobi.py). The semi-major axes are constant; the
state is made of the dimensionless angular-momentum and eccentricity vectors
of every orbit, innermost first,

    y = [j1, e1, j2, e2, ...],   |j| = sqrt(1 - e^2) along the orbit normal,
                                 e along the pericentre, of length e,

and steps cover many orbits: the von Zeipel-Lidov-Kozai (ZLK) cycles of
thousands of orbital periods take a few hundred steps.

Averaging
---------
In Jacobi vectors w_k (outer minus inner barycentre) the Hamiltonian is a sum
of Kepler problems, which fix the semi-major axes, plus, for every orbit K,
the difference between the attraction of its two subsystems I and O and that
of two point masses. Bodies at b_i and b_j from their own barycentres give,
with R = w_K and s = b_j - b_i,

    -G sum_(i in I, j in O) m_i m_j / |R + s|,

expanded in Legendre polynomials of s/R. The dipole vanishes, and at the next
two orders so do the products of positions on opposite sides, because each
side is measured from its barycentre. What remains is linear in the second
and third moments of each subsystem S, with M' the mass opposite to it:

    quadrupole: -G M' [3 R.S2.R - R^2 tr S2] / (2 R^5),   S2 = sum m b b,
    octupole:   -+G M' [5 S3(R,R,R) - 3 R^2 S3(1,R)] / (2 R^7),   S3 = sum m b b b,

(- for the inner subsystem, + for the outer one). The orbits inside S give
its moments exactly:

    S2 = sum_k mu_k w_k w_k,
    S3 = sum_k mu_k (M_I - M_O)/M w_k w_k w_k
         + 3 sum_(l inside k) mu_l c_lk Sym(w_k w_l w_l),

with c_lk = -M_O/M or +M_I/M (masses of the sides of k) for an orbit l in the
inner or the outer side of k. The orbital phases being independent, each
factor is then averaged over its own Kepler ellipse:

    <w> = -3/2 a e,    <w w> = a^2/2 [j^2 1 - j j + 5 e e],
    <R R/R^5> = (1 - n n) / (2 A^3 J^3),   <R/R^5> = E / (A^4 J^5),
    <R_a R_b R_c/R^7> = (P_ab E_c + P_ac E_b + P_bc E_a) / (4 A^4 J^5),

A, J, E, n being those of K and P = 1 - n n.

Hamiltonian
-----------
In energy units, it is the sum of

* the quadrupole term of every orbit k inside another one K,

      Phi_quad = G mu_k M' a^2 / (8 A^3 J^3)
                 [1 - 6 e^2 - 3 (j.n)^2 + 15 (e.n)^2],

* its octupole term (zero if the masses joined by k are equal, or if K is
  circular; the sign changes if k is in the outer side of K),

      Phi_oct = 15 G mu_k M' (M_I - M_O) a^3 / (64 M_k A^4 J^5)
                [(e.E) (8 e^2 - 1 - 35 (e.n)^2 + 5 (j.n)^2)
                 + 10 (e.n)(j.n)(j.E)],

* with four or more bodies, the octupole-order term of every three nested
  orbits, l inside k inside K (Hamers & Portegies Zwart 2016),

      Phi_lkK = +-3 G M' mu_l c_lk a_l^2 a_k / (32 A^4 J^5)
                [3 (2 E.S.e_k + (e_k.E) tr S)
                 - 15 (2 (e_k.n) n.S.E + (e_k.E) n.S.n)],
      S = j_l^2 1 - j_l j_l + 5 e_l e_l,

  + if k is in the inner side of K,

* optionally the orbit average of the 1PN correction of every orbit as if it
  joined two point masses, -3 G^2 M_k^2 mu_k / (c^2 a^2 |j|) (the part that
  depends on the state; it makes the pericentre advance at the
  general-relativistic rate). The 1PN cross terms between orbits are left
  out,

* optionally the oblateness (J2 only: higher zonal harmonics raise
  ``ValueError``) of any of the bodies, with fixed spin axes
  s, averaged over every orbit that contains the body. A body of mass m_o
  and radius R, with a mass M' on the other side of an orbit, contributes

      Phi_J2 = G m_o M' J2 R^2 / (4 a^3) [1/|j|^3 - 3 (j.s)^2/|j|^5],

  which turns the node and the pericentre at the rates of
  ``exotides.zonal.j2_secular_rates`` (leading order in the ratio of
  semi-major axes for orbits that contain the body in a larger subsystem).

For triples these are the classical terms (Harrington 1968; Ford, Kozinsky &
Rasio 2000; Naoz et al. 2013; vector form as in Tremaine, Touma &
Namouni 2009, Liu, Munoz & Lai 2015, Petrovich 2015). The tests check
every averaged term against numerical quadrature of the exact Legendre terms
of the sum over bodies.

The equations of motion are not written out by hand: each orbit, with
Lambda = mu sqrt(G M a), obeys the Milankovitch equations

    dj/dt = -(j x dH/dj + e x dH/de) / Lambda,
    de/dt = -(j x dH/de + e x dH/dj) / Lambda,

whose gradients are differentiated automatically from the Hamiltonian
while tracing (one pass of vector-mode forward differentiation). They keep
e.j = 0, |e|^2 + |j|^2 = 1, the energy and the total angular momentum
sum_k Lambda_k j_k exactly; the integrator keeps them to round-off.
With oblate bodies only the component of the angular momentum along the
spin axes is conserved, if they all share one (exotides/zonal.py). Further
terms (tides, spin) can be added as more Hamiltonian terms through
``extra_terms``.

``SinglyAveragedTriple`` averages over the inner orbit only and integrates
the outer orbit itself (state ``[j1, e1, r2, v2]``), with the inner-averaged
terms

    Phi_quad = -G mu1 m2 a1^2 / (4 r2^3) [1 - 6 e1^2 - 3 (j1.u)^2 + 15 (e1.u)^2],
    Phi_oct  = 5 G mu1 m2 (m0 - m1) a1^3 / (16 M12 r2^4)
               (e1.u) [3 - 24 e1^2 + 35 (e1.u)^2 - 15 (j1.u)^2],

u = r2/|r2|: it keeps the terms that depend on the phase of the outer
orbit, such as the evection of a moon perturbed by its planet's star, which
the double average removes. Its 1PN term is that of the inner orbit alone.

Validity
--------
``validity`` measures how far a solution is from the limits of the
approximation, and ``integrate`` warns (``RuntimeWarning``) if any output
state is beyond them (``VALIDITY_LIMITS``). For an orbit k inside K, with
capitals for K, M' the mass on the other side of K and M_k, M_K the masses
of both orbits, the largest value among all of these pairs is taken:

* "hierarchy" (k directly inside K): the smallest stable A (1 - E)/a over
  its value. The former is that of Mardling & Aarseth (2001), or, for M'
  more than five times M_k, that of an inner orbit of ``MOON_HILL_FRACTION``
  Hill radii at the outer pericentre. Beyond 1 the system is likely to be
  unstable;
* "outer average" (not in the singly averaged model): eps/|j|, with

      eps = M' / sqrt(M_k M_K) [a / (A (1 - E^2))]^(3/2),

  the size of the oscillation of j along the orbit K, which the average
  over K removes (Luo, Katz & Dong 2016; Grishin, Perets & Fragione 2018).
  It matters most at the eccentricity maxima, where |j| is small;
* "inner average": 5 pi (M'/M_k) [a / (A (1 - E))]^3 / |j|, the change of j
  in one period of k, which every model removes (Antonini & Perets 2012);
* "oblate radius": the radius of an oblate body over the pericentre distance
  of the orbits that contain it. Beyond 1 the bodies have collided.

The limits of the two averages come from 24 direct three-body integrations
over four ZLK timescales (a2/a1 = 6-16, i = 50-86 degrees, m1 = 0.001 and
0.5). The relative error of the smallest |j1| was, in the doubly averaged
model, at most 1.7 eps/|j1| up to its limit of 0.1 (15 % there) and 14-93 %
beyond; in the singly averaged one, below 4 % up to its limit of 0.2 and
2-48 % beyond.

The averages also assume that no two periods are commensurable: mean-motion
resonances, which matter for planets on neighbouring orbits, are not
described, and ``validity`` does not look for them.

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

from ._autodiff import gradient
from ..core import TidesSolver, vector_error_groups
from ..generic import make_mincseries
from ..hierarchy import HierarchicalSystemTemplates, MOON_HILL_FRACTION
from ..jacobi import JacobiTransform, orbits_from_system, orbits_from_tree
from ..zonal import append_zonal_params, zonal_structure

#: Parameter vector layout of a triple: [G, m0, m1, m2, a1, a2, c], then the
#: block [J2, R, kx, ky, kz] of every oblate body. With N bodies, N masses
#: and N - 1 semi-major axes.
PARAMS = ("G", "m0", "m1", "m2", "a1", "a2", "c")
J2_PARAM_COUNT = 5

#: Orbits of a triple, as (inner bodies, outer bodies).
TRIPLE_ORBITS = (((0,), (1,)), ((0, 1), (2,)))

#: Largest values of the measures of ``validity`` (module docstring) before ``integrate`` warns.
VALIDITY_LIMITS = {"hierarchy": 1.0, "outer average": 0.1, "inner average": 0.2, "oblate radius": 1.0}

_VALIDITY_MESSAGES = {
    "hierarchy": "the system is not hierarchical enough and is likely to be unstable; integrate the full N-body problem",
    "outer average": "an orbit changes too much along one period of an outer one to be averaged over it, and the "
                     "eccentricity maxima are unreliable; use SinglyAveragedTriple (triples) or the full N-body problem",
    "inner average": "an orbit changes too much in one of its own periods to be averaged, and the "
                     "eccentricity maxima are unreliable; integrate the full N-body problem",
    "oblate radius": "a pericentre is inside an oblate body",
}


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


# ---------------------------------------------------------------------------
# Hamiltonian and equations of motion
# ---------------------------------------------------------------------------

class _Orbit:
    """Constant data of one orbit of the tree: the bodies and masses of its two sides, and its ``a``."""

    def __init__(self, sides, masses, a):
        self.sides = sides
        self.bodies = frozenset(sides[0] + sides[1])
        self.m_in, self.m_out = (sum((masses[b] for b in side[1:]), masses[side[0]]) for side in sides)
        self.mass = self.m_in + self.m_out
        self.mu = self.m_in * self.m_out / self.mass
        self.a = a

    def side_of(self, bodies):
        """0 or 1 if the inner or outer subsystem holds ``bodies``, None if they are not on one side."""
        for side in (0, 1):
            if set(bodies) <= set(self.sides[side]):
                return side
        return None

    def opposite_mass(self, side):
        return self.m_in if side else self.m_out


def _unpack(p, orbits):
    """``(G, masses, orbits as _Orbit, c, index of the first oblate block)``."""
    n = len(orbits) + 1
    masses = [p[1 + b] for b in range(n)]
    return p[0], masses, [_Orbit(o, masses, p[n + 1 + k]) for k, o in enumerate(orbits)], p[2 * n], 2 * n + 1


def _nested(orbits):
    """``(k, K, side)`` for every orbit k contained in one side (0 inner, 1 outer) of an orbit K."""
    for K, outer in enumerate(orbits):
        for k, inner in enumerate(orbits):
            if k != K:
                side = outer.side_of(inner.bodies)
                if side is not None:
                    yield k, K, side


def _oblate_terms(p, oblate, orbits):
    """J2 interactions ``(k, G m_o M' J2 R^2, spin axis)`` of the oblate bodies with each orbit k."""
    G, masses, orbits, _, first = _unpack(p, orbits)
    for slot, body in enumerate(oblate):
        base = first + J2_PARAM_COUNT * slot
        j2, radius, *axis = (p[base + k] for k in range(J2_PARAM_COUNT))
        strength = G * masses[body] * j2 * radius * radius
        for k, orbit in enumerate(orbits):
            side = orbit.side_of((body,))
            if side is not None:
                yield k, strength * orbit.opposite_mass(side), axis


def _j2_bodies(oblate, n_bodies):
    """Indices of the oblate bodies (any form of ``zonal_structure``), which may only have J2 here."""
    structure = zonal_structure(oblate, n_bodies)
    for body, degrees in structure:
        if degrees != (2,):
            names = ", ".join(f"J{n}" for n in degrees)
            raise ValueError(f"the averaged models only include J2; body {body} has {names} "
                             "(use the N-body equations for the other harmonics)")
    return tuple(body for body, _ in structure)


def _averaged_j2(strength, a, j, axis):
    """Orbit average of a J2 interaction (module docstring)."""
    j_sq = _dot(j, j)
    jk = _dot(j, axis)
    return strength / (4.0 * a ** 3) * (1.0 - 3.0 * jk * jk / j_sq) / (j_sq * j_sq ** 0.5)


def _pn_term(G, c, orbit, j):
    """Orbit average of the 1PN correction of an orbit (module docstring)."""
    return -3.0 * (G * orbit.mass) ** 2 * orbit.mu / (c * c * orbit.a * orbit.a * _dot(j, j) ** 0.5)


def secular_hamiltonian(y, p, octupole=True, relativity=False, oblate=(), orbits=TRIPLE_ORBITS):
    """
    Hamiltonian averaged over every orbit (module docstring) of the state
    ``y`` (``[j1, e1, j2, e2, ...]``) and parameters ``p`` (``PARAMS``) of
    the hierarchy ``orbits``. Works on numbers and on traced values alike.
    """
    G, _, tree, c, _ = _unpack(p, orbits)
    j = [y[6 * k:6 * k + 3] for k in range(len(tree))]
    e = [y[6 * k + 3:6 * k + 6] for k in range(len(tree))]
    j_sq = [_dot(v, v) for v in j]
    j_norm = [v ** 0.5 for v in j_sq]
    nested = list(_nested(tree))
    H = 0.0
    for k, K, side in nested:
        inner, outer = tree[k], tree[K]
        jn = _dot(j[k], j[K]) / j_norm[K]
        en = _dot(e[k], j[K]) / j_norm[K]
        e_sq = _dot(e[k], e[k])
        strength = G * inner.mu * outer.opposite_mass(side)
        H = H + (strength * inner.a * inner.a / (8.0 * outer.a ** 3)) \
            * (1.0 - 6.0 * e_sq - 3.0 * jn * jn + 15.0 * en * en) / (j_sq[K] * j_norm[K])
        if not octupole:
            continue
        sign = -1.0 if side else 1.0
        eE = _dot(e[k], e[K])
        bracket = eE * (8.0 * e_sq - 1.0 - 35.0 * en * en + 5.0 * jn * jn) + 10.0 * en * jn * _dot(j[k], e[K])
        J5 = j_sq[K] * j_sq[K] * j_norm[K]
        H = H + (sign * 15.0 / 64.0) * strength * (inner.m_in - inner.m_out) * inner.a ** 3 \
            / (inner.mass * outer.a ** 4) * bracket / J5
        # Orbits inside k: its displacement of their barycentre couples them to K.
        for low, middle, inner_side in nested:
            if middle != k:
                continue
            jl, el = j[low], e[low]
            lever = inner.opposite_mass(inner_side) / inner.mass * (sign if inner_side else -sign)
            jln = _dot(jl, j[K]) / j_norm[K]
            eln = _dot(el, j[K]) / j_norm[K]
            jlE, elE = _dot(jl, e[K]), _dot(el, e[K])
            S_trace = 2.0 * j_sq[low] + 5.0 * _dot(el, el)
            S_Ee = j_sq[low] * eE - jlE * _dot(jl, e[k]) + 5.0 * elE * _dot(el, e[k])
            S_nE = 5.0 * eln * elE - jln * jlE
            S_nn = j_sq[low] - jln * jln + 5.0 * eln * eln
            bracket = 3.0 * (2.0 * S_Ee + eE * S_trace) - 15.0 * (2.0 * en * S_nE + eE * S_nn)
            H = H + (3.0 / 32.0) * G * outer.opposite_mass(side) * tree[low].mu * lever \
                * tree[low].a * tree[low].a * inner.a / outer.a ** 4 * bracket / J5
    if relativity:
        for k, orbit in enumerate(tree):
            H = H + _pn_term(G, c, orbit, j[k])
    for k, strength, axis in _oblate_terms(p, oblate, orbits):
        H = H + _averaged_j2(strength, tree[k].a, j[k], axis)
    return H


def _milankovitch(y, grad, k, lam):
    """``[dj/dt, de/dt]`` of the orbit at ``y[6k:6k + 6]`` from the gradient of the Hamiltonian."""
    j, e = y[6 * k:6 * k + 3], y[6 * k + 3:6 * k + 6]
    gj, ge = grad[6 * k:6 * k + 3], grad[6 * k + 3:6 * k + 6]
    a, b = _cross(j, gj), _cross(e, ge)
    c, d = _cross(j, ge), _cross(e, gj)
    return [-(a[i] + b[i]) / lam for i in range(3)] + [-(c[i] + d[i]) / lam for i in range(3)]


def _total(hamiltonian, extra_terms, p):
    """``hamiltonian(y)`` plus the ``extra_terms``, as a function of ``y``."""
    return lambda y: sum((term(y, p) for term in extra_terms), hamiltonian(y))


def secular_rhs(octupole=True, relativity=False, extra_terms=(), oblate=(), orbits=TRIPLE_ORBITS):
    """
    Right-hand side ``rhs(t, y, p)`` of the secular equations for
    ``make_mincseries`` (six variables per orbit; parameters ``PARAMS``,
    then those of the oblate bodies and those of ``extra_terms``). Each
    extra term is a function ``term(y, p)`` returning a Hamiltonian
    contribution (energy units) with the operations of exotides/generic/tracing.py.
    """
    def rhs(t, y, p):
        G, _, tree, _, _ = _unpack(p, orbits)
        grad = gradient(_total(lambda z: secular_hamiltonian(z, p, octupole, relativity, oblate, orbits),
                               extra_terms, p), y)
        out = []
        for k, orbit in enumerate(tree):
            out += _milankovitch(y, grad, k, orbit.mu * (G * orbit.mass * orbit.a) ** 0.5)
        return out
    return rhs


# ---------------------------------------------------------------------------
# Orbital elements <-> vectors
# ---------------------------------------------------------------------------

def vectors_from_elements(e, i, omega, Omega):
    """``(j, e_vec)`` of an orbit from e, inclination, argument of pericentre and node (radians)."""
    ci, si = math.cos(i), math.sin(i)
    cw, sw = math.cos(omega), math.sin(omega)
    cO, sO = math.cos(Omega), math.sin(Omega)
    normal = np.array([si * sO, -si * cO, ci])
    pericentre = np.array([cw * cO - sw * sO * ci, cw * sO + sw * cO * ci, sw * si])
    return math.sqrt(1.0 - e * e) * normal, e * pericentre


def elements_from_vectors(j, e_vec):
    """``(e, i, omega, Omega)`` (radians) from the vectors of one orbit, relative to the xy plane."""
    j = np.asarray(j, dtype=float)
    e_vec = np.asarray(e_vec, dtype=float)
    e = float(np.linalg.norm(e_vec))
    normal = j / np.linalg.norm(j)
    i = math.acos(max(-1.0, min(1.0, normal[2])))
    Omega = math.atan2(normal[0], -normal[1])
    node = np.array([math.cos(Omega), math.sin(Omega), 0.0])
    omega = math.atan2(float(np.dot(np.cross(node, e_vec), normal)), float(np.dot(node, e_vec)))
    return e, i, omega, Omega


def _osculating(r, v, GM):
    """``(a, e vector, j vector)`` of relative positions and velocities of shape (steps, 3)."""
    r_norm = np.linalg.norm(r, axis=1)
    h = np.cross(r, v)
    a = 1.0 / (2.0 / r_norm - np.sum(v * v, axis=1) / GM)
    e_vec = np.cross(v, h) / GM - r / r_norm[:, None]
    e_sq = np.sum(e_vec * e_vec, axis=1)
    j = h / np.linalg.norm(h, axis=1)[:, None] * np.sqrt(np.maximum(1.0 - e_sq, 0.0))[:, None]
    return a, e_vec, j


def _angular_momentum(p, orbits, k):
    """Lambda of the orbit k."""
    G, _, tree, _, _ = _unpack([float(x) for x in p], orbits)
    return tree[k].mu * math.sqrt(G * tree[k].mass * tree[k].a)


class _AveragedModel:
    """What all the models share: construction, parameters, validity and integration."""

    def __init__(self, orbits, octupole, relativity, extra_terms, n_extra_params, use_numba, oblate):
        self.orbits = orbits
        self.n_bodies = n = len(orbits) + 1
        self.octupole = octupole
        self.relativity = relativity
        self.extra_terms = tuple(extra_terms)
        self.oblate = _j2_bodies(oblate, n)
        self.nvar = 6 * (n - 1)
        self.npar = 2 * n + 1 + J2_PARAM_COUNT * len(self.oblate) + n_extra_params
        self.mincseries = make_mincseries(self._make_rhs(), self.nvar, self.npar, use_numba=use_numba)

    @staticmethod
    def _params(masses, axes, G, c, extra, oblateness):
        if len(axes) != len(masses) - 1:
            raise ValueError(f"{len(masses)} bodies need {len(masses) - 1} semi-major axes, got {len(axes)}")
        p = np.array([G, *masses, *axes, 0.0 if c is None else c], dtype=np.float64)
        if oblateness:
            _j2_bodies(oblateness, len(masses))
            p = append_zonal_params(p, oblateness, n_bodies=len(masses))
        return np.array([*p, *extra], dtype=np.float64)

    def energy(self, y, p):
        """Value of the Hamiltonian (with ``extra_terms``)."""
        return float(_total(lambda z: self._hamiltonian(z, p), self.extra_terms, p)([float(v) for v in y]))

    def _measures(self, y, p):
        # name -> (largest value, orbits it comes from), see the module docstring.
        y = np.atleast_2d(np.asarray(y, dtype=float))
        p = [float(x) for x in p]
        _, _, tree, _, first = _unpack(p, self.orbits)
        geometry = self._geometry(y, p)           # (a, e, |j|, normal) of every orbit
        measures = {}

        def record(name, values, *orbits):
            value = float(np.max(values))
            if name not in measures or value > measures[name][0]:
                measures[name] = value, orbits

        for k, K, side in _nested(tree):
            inner, outer = tree[k], tree[K]
            a, _, j, normal = geometry[k]
            A, E, _, Normal = geometry[K]
            M = outer.opposite_mass(side)
            q = M / inner.mass
            pericentre = A * (1.0 - E) / a
            # Stability; the outer orbit of the singly averaged model may be unbound.
            bound = E < 1.0
            if len(inner.bodies) == len(outer.sides[side]) and np.any(bound):
                if q <= 5.0:
                    inclination = np.arccos(np.clip(np.sum(normal * Normal, axis=1), -1.0, 1.0))
                    e = np.where(bound, E, 0.0)
                    smallest = 2.8 * ((1.0 + q) * (1.0 + e) / np.sqrt(1.0 - e)) ** 0.4 \
                        * (1.0 - 0.3 * inclination / math.pi)
                else:
                    smallest = np.full(len(y), (3.0 * q) ** (1.0 / 3.0) / MOON_HILL_FRACTION)
                record("hierarchy", (smallest / pericentre)[bound], k, K)
            if self._averages_every_orbit:
                eps = M / math.sqrt(inner.mass * outer.mass) * (a / (A * (1.0 - E * E))) ** 1.5
                record("outer average", eps / j, k, K)
            record("inner average", 5.0 * math.pi * q / pericentre ** 3 / j, k, K)
        for slot, body in enumerate(self.oblate):
            radius = p[first + J2_PARAM_COUNT * slot + 1]
            for k, orbit in enumerate(tree):
                if body in orbit.bodies:
                    a, e, *_ = geometry[k]
                    record("oblate radius", radius / (a * (1.0 - e)), k)
        return measures

    def validity(self, y, p):
        """
        Measures of the validity of the model (module docstring) for one
        state or an array of them: a dict with the largest value of each,
        to be compared with ``VALIDITY_LIMITS``.
        """
        return {name: value for name, (value, _) in self._measures(y, p).items()}

    def integrate(self, y0, p, tini, tend, dt, **solver_kwargs):
        """
        Integrate with ``TidesSolver`` (``solver_kwargs`` such as
        ``tolrel``/``tolabs``; by default the vectors of the state are
        separate error-control groups). Returns ``(t, states)``.

        Warns if any of the returned states is outside the validity of the
        model (``validity``). Only those are checked: choose ``dt`` short
        enough to sample the eccentricity maxima.
        """
        p = np.asarray(p, dtype=np.float64)
        if len(p) != self.npar:
            raise ValueError(f"the model has {self.npar} parameters (oblate bodies: {self.oblate}), got {len(p)}")
        if self.relativity and not p[2 * self.n_bodies] > 0.0:
            raise ValueError("relativity=True needs the speed of light: params(..., c=...)")
        if "error_groups" not in solver_kwargs:
            solver_kwargs["error_groups"] = vector_error_groups(self.nvar)
        solver = TidesSolver(self.mincseries, self.nvar, self.npar, **solver_kwargs)
        self.solver = solver
        t, states = solver.solve(np.asarray(y0, dtype=np.float64), p, tini, tend, dt)
        for name, (value, orbits) in self._measures(states, p).items():
            if value > VALIDITY_LIMITS[name]:
                where = " inside ".join(str(self.orbits[k]) for k in orbits)
                warnings.warn(f"{type(self).__name__}: {_VALIDITY_MESSAGES[name]} "
                              f"({name}: {value:.3g}, limit {VALIDITY_LIMITS[name]:g}, orbit {where})",
                              RuntimeWarning, stacklevel=2)
        return t, states


class _FullyAveraged(_AveragedModel):
    """Averaged over every orbit."""

    _averages_every_orbit = True

    def _make_rhs(self):
        return secular_rhs(self.octupole, self.relativity, self.extra_terms, self.oblate, self.orbits)

    def _hamiltonian(self, y, p):
        return secular_hamiltonian(y, p, self.octupole, self.relativity, self.oblate, self.orbits)

    def _geometry(self, y, p):
        out = []
        for k in range(self.n_bodies - 1):
            j = y[:, 6 * k:6 * k + 3]
            j_norm = np.linalg.norm(j, axis=1)
            out.append((p[self.n_bodies + 1 + k], np.linalg.norm(y[:, 6 * k + 3:6 * k + 6], axis=1),
                        j_norm, j / j_norm[:, None]))
        return out

    @staticmethod
    def state(*elements):
        """
        State vector from the elements ``(e, i, omega, Omega)`` (radians) of
        every orbit, in the order of ``orbits`` (innermost first).
        """
        return np.concatenate([np.concatenate(vectors_from_elements(*orbit)) for orbit in elements])

    @staticmethod
    def elements(y):
        """Elements ``(e, i, omega, Omega)`` of every orbit of a state."""
        y = np.asarray(y, dtype=float)
        return tuple(elements_from_vectors(y[k:k + 3], y[k + 3:k + 6]) for k in range(0, len(y), 6))

    @staticmethod
    def mutual_inclination(y, first=0, second=1):
        """Angle between the normals of two orbits (radians), for one state or an array of them."""
        y = np.atleast_2d(np.asarray(y, dtype=float))
        n1, n2 = (y[:, 6 * k:6 * k + 3] / np.linalg.norm(y[:, 6 * k:6 * k + 3], axis=1)[:, None]
                  for k in (first, second))
        values = np.arccos(np.clip(np.sum(n1 * n2, axis=1), -1.0, 1.0))
        return values if values.size > 1 else float(values[0])


class SecularHierarchy(_FullyAveraged):
    """
    Hierarchy of any number of bodies averaged over all its orbits (module
    docstring), traced once.

    ``from_template`` and ``from_state`` build the model, its initial state
    and its parameters together.

    Parameters
    ----------
    hierarchy : nested pairs or sequence of (inner_bodies, outer_bodies)
        The tree, as in ``exotides.jacobi``: ``((0, 1), (2, 3))`` for two
        binaries in orbit around each other, or the ``orbits`` of a
        ``JacobiTransform``.
    octupole, relativity : bool
        Include the terms of octupole order and the 1PN precession of every
        orbit.
    extra_terms : sequence of callables
        More Hamiltonian terms ``term(y, p)``; their parameters
        (``n_extra_params`` of them) are the last ones of ``p``, after
        ``PARAMS`` and the oblate bodies.
    use_numba : bool, "scalar", "vectorized" or None
        Passed to ``make_mincseries``.
    oblate : sequence of int, or dict
        Indices of the oblate bodies, or the ``oblateness`` given to
        ``params``.

    Attributes
    ----------
    orbits : tuple of (inner_bodies, outer_bodies)
        The orbits, in the order of the state and of the semi-major axes.
    """

    def __init__(self, hierarchy, octupole=True, relativity=False, extra_terms=(), n_extra_params=0,
                 use_numba=None, oblate=()):
        super().__init__(_as_orbits(hierarchy), octupole, relativity, extra_terms, n_extra_params, use_numba, oblate)

    @staticmethod
    def params(masses, axes, G=1.0, c=None, extra=(), oblateness=None):
        """
        Parameter vector ``[G, *masses, *axes, c]``, with one semi-major
        axis per orbit, followed by the block of every body of
        ``oblateness`` (the specification of exotides/zonal.py, e.g.
        ``{0: {"J2": 1e-3, "radius": 0.01}}``; its bodies must be those of
        the model's ``oblate``) and by ``extra``.
        """
        return _AveragedModel._params(masses, axes, G, c, extra, oblateness)

    @classmethod
    def from_state(cls, state, masses, hierarchy, G=1.0, c=None, oblateness=None, **options):
        """
        Model, initial state and parameters from an N-body state
        (``[x, y, z, vx, vy, vz]`` per body): ``(model, y0, p)``. The 1PN
        terms are included if ``c`` is given; ``options`` go to the class.

        The elements are the osculating ones at that instant, which differ
        from the averaged ones by the short-period terms.
        """
        model = cls(hierarchy, relativity=c is not None, oblate=oblateness or (), **options)
        y0, axes = model.osculating(state, masses, G)
        if not np.all(axes > 0.0):
            raise ValueError("every orbit of the hierarchy must be bound")
        return model, y0, cls.params(masses, axes, G=G, c=c, oblateness=oblateness)

    @classmethod
    def from_template(cls, key, masses, elements=None, G=1.0, c=None, oblateness=None, **options):
        """
        ``from_state`` with the initial conditions that
        ``HierarchicalSystemTemplates.solve_nbody`` would integrate for the
        same arguments. Any template of two bodies or more.
        """
        if elements is None:
            elements = HierarchicalSystemTemplates.default_elements(key, masses=masses)
        system = HierarchicalSystemTemplates.build(key, masses, elements, G=G)
        state, p, nodes = system.generate()
        return cls.from_state(state, p[1:], orbits_from_system(system, nodes), G=G, c=c, oblateness=oblateness,
                              **options)

    def osculating(self, states, masses, G=1.0):
        """
        ``(y, axes)``: the vectors (state of this model) and semi-major axes
        of the osculating orbits of one N-body state, or of an array of
        them, to compare both integrations.
        """
        states = np.asarray(states, dtype=np.float64)
        transform = JacobiTransform([float(m) for m in masses], self.orbits)
        w = transform.to_jacobi(np.atleast_2d(states))
        y, axes = [], []
        for k in range(1, self.n_bodies):
            GM = G * sum(transform.masses[b] for side in self.orbits[k - 1] for b in side)
            a, e_vec, j = _osculating(w[:, 6 * k:6 * k + 3], w[:, 6 * k + 3:6 * k + 6], GM)
            y += [j, e_vec]
            axes.append(a)
        y, axes = np.concatenate(y, axis=1), np.stack(axes, axis=1)
        return (y[0], axes[0]) if states.ndim == 1 else (y, axes)

    def angular_momentum(self, y, p):
        """Total angular momentum vector, sum of Lambda_k j_k."""
        y = np.asarray(y, dtype=float)
        return sum(_angular_momentum(p, self.orbits, k) * y[6 * k:6 * k + 3] for k in range(len(self.orbits)))

    def zlk_timescale(self, p, inner=0, outer=1):
        """
        Quadrupole ZLK timescale (M_k/(n_k M')) (A/a)^3 of the orbit ``inner``
        under ``outer``, without the eccentricity factor (1 - E^2)^(3/2).
        """
        G, _, tree, _, _ = _unpack([float(x) for x in p], self.orbits)
        k, K = tree[inner], tree[outer]
        side = K.side_of(k.bodies)
        if inner == outer or side is None:
            raise ValueError(f"orbit {inner} is not inside orbit {outer}")
        return k.mass / K.opposite_mass(side) * (K.a / k.a) ** 3 / math.sqrt(G * k.mass / k.a ** 3)


def _as_orbits(hierarchy):
    """Orbits of nested pairs of indices, or the orbits themselves, validated."""
    # The first orbit joins two single bodies, ((a,), (b,)); the nodes of a tree always have two parts.
    first = hierarchy[0]
    if isinstance(first, (int, np.integer)) or isinstance(first[0], (int, np.integer)) or len(first[0]) != 1:
        return orbits_from_tree(hierarchy)[0]
    orbits = tuple((tuple(inner), tuple(outer)) for inner, outer in hierarchy)
    subsystems = {frozenset((b,)) for b in range(len(orbits) + 1)}
    for inner, outer in orbits:
        sides = {frozenset(inner), frozenset(outer)}
        if len(sides) != 2 or not sides <= subsystems:
            raise ValueError(f"orbits must join two subsystems formed before, innermost first; got {hierarchy!r}")
        subsystems = (subsystems - sides) | {frozenset(inner + outer)}
    return orbits


class SecularTriple(_FullyAveraged):
    """
    Doubly averaged hierarchical triple (bodies 0 and 1 in the inner orbit),
    traced once: ``SecularHierarchy(((0, 1), 2))`` with ``params`` and
    ``state`` for its two orbits. Same options as ``SecularHierarchy``.
    """

    def __init__(self, octupole=True, relativity=False, extra_terms=(), n_extra_params=0, use_numba=None, oblate=()):
        super().__init__(TRIPLE_ORBITS, octupole, relativity, extra_terms, n_extra_params, use_numba, oblate)

    @staticmethod
    def params(masses, a1, a2, G=1.0, c=None, extra=(), oblateness=None):
        """``SecularHierarchy.params`` for the semi-major axes ``a1`` (inner) and ``a2`` (outer)."""
        return _AveragedModel._params(masses, (a1, a2), G, c, extra, oblateness)

    @staticmethod
    def angular_momentum(y, p):
        """Total angular momentum vector Lambda1 j1 + Lambda2 j2."""
        y = np.asarray(y, dtype=float)
        return _angular_momentum(p, TRIPLE_ORBITS, 0) * y[0:3] + _angular_momentum(p, TRIPLE_ORBITS, 1) * y[6:9]

    @staticmethod
    def zlk_timescale(p):
        """
        Quadrupole ZLK timescale (1/n1)(M12/m2)(a2/a1)^3 without the
        eccentricity factor (1 - e2^2)^(3/2), n1 the inner mean motion.
        """
        G, m0, m1, m2, a1, a2 = (float(p[k]) for k in range(6))
        M12 = m0 + m1
        return (M12 / m2) * (a2 / a1) ** 3 / math.sqrt(G * M12 / a1 ** 3)


# ---------------------------------------------------------------------------
# Singly averaged model: averaged over the inner orbit only
# ---------------------------------------------------------------------------

def singly_averaged_potential(y, p, octupole=True, relativity=False, oblate=()):
    """
    Inner-orbit average of the interaction (module docstring) for the state
    ``[j1, e1, r2, v2]`` (only the first nine entries are used), plus the
    1PN term of the inner orbit if requested and the J2 terms of the bodies
    ``oblate`` (averaged over the inner orbit, exact on the outer one).
    """
    G, m0, m1, m2, a1, a2, c = (p[k] for k in range(7))
    j1, e1, r2 = y[0:3], y[3:6], y[6:9]
    M12 = m0 + m1
    mu1 = m0 * m1 / M12
    r_sq = _dot(r2, r2)
    r_norm = r_sq ** 0.5
    ju = _dot(j1, r2) / r_norm
    eu = _dot(e1, r2) / r_norm
    e1_sq = _dot(e1, e1)
    Phi = -(G * mu1 * m2 * a1 * a1 / 4.0) * (1.0 - 6.0 * e1_sq - 3.0 * ju * ju + 15.0 * eu * eu) / (r_sq * r_norm)
    if octupole:
        Phi = Phi + (5.0 / 16.0) * G * mu1 * m2 * (m0 - m1) * a1 ** 3 / M12 \
            * eu * (3.0 - 24.0 * e1_sq + 35.0 * eu * eu - 15.0 * ju * ju) / (r_sq * r_sq)
    if relativity:
        Phi = Phi + _pn_term(G, c, _unpack(p, TRIPLE_ORBITS)[2][0], j1)
    for orbit, strength, axis in _oblate_terms(p, oblate, TRIPLE_ORBITS):
        if orbit == 0:
            Phi = Phi + _averaged_j2(strength, a1, j1, axis)
        else:
            s = _dot(r2, axis)
            Phi = Phi + 0.5 * strength * (3.0 * s * s / r_sq - 1.0) / (r_sq * r_norm)
    return Phi


def singly_averaged_rhs(octupole=True, relativity=False, extra_terms=(), oblate=()):
    """
    Right-hand side of the singly averaged model (state
    ``[j1, e1, r2, v2]``, parameters ``PARAMS`` then those of
    the oblate bodies and of ``extra_terms``, functions ``term(y, p)`` of the first nine state
    entries giving more potential terms).
    """
    def rhs(t, y, p):
        grad = gradient(_total(lambda z: singly_averaged_potential(z, p, octupole, relativity, oblate),
                               extra_terms, p), y[0:9])
        G, m0, m1, m2, a1 = (p[k] for k in range(5))
        M12 = m0 + m1
        M = M12 + m2
        mu2 = M12 * m2 / M
        out = _milankovitch(y, grad, 0, m0 * m1 / M12 * (G * M12 * a1) ** 0.5)
        r2, v2 = y[6:9], y[9:12]
        r_sq = _dot(r2, r2)
        kepler = G * M / (r_sq * r_sq ** 0.5)
        out += [v2[k] for k in range(3)]
        out += [-kepler * r2[k] - grad[6 + k] / mu2 for k in range(3)]
        return out
    return rhs


class SinglyAveragedTriple(_AveragedModel):
    """
    Hierarchical triple averaged over the inner orbit only (module
    docstring), traced once. Same parameters as ``SecularTriple``
    (``a2`` is not used: the outer orbit is integrated).
    """

    _averages_every_orbit = False
    params = staticmethod(SecularTriple.params)

    def __init__(self, octupole=True, relativity=False, extra_terms=(), n_extra_params=0, use_numba=None, oblate=()):
        super().__init__(TRIPLE_ORBITS, octupole, relativity, extra_terms, n_extra_params, use_numba, oblate)

    def _make_rhs(self):
        return singly_averaged_rhs(self.octupole, self.relativity, self.extra_terms, self.oblate)

    def _geometry(self, y, p):
        j1 = np.linalg.norm(y[:, 0:3], axis=1)
        a2, e2, _ = _osculating(y[:, 6:9], y[:, 9:12], p[0] * (p[1] + p[2] + p[3]))
        h2 = np.cross(y[:, 6:9], y[:, 9:12])
        return [(p[4], np.linalg.norm(y[:, 3:6], axis=1), j1, y[:, 0:3] / j1[:, None]),
                (a2, np.linalg.norm(e2, axis=1), None, h2 / np.linalg.norm(h2, axis=1)[:, None])]

    @staticmethod
    def state(inner, r2, v2):
        """State from the inner elements ``(e, i, omega, Omega)`` and the outer relative position and velocity."""
        j1, e1 = vectors_from_elements(*inner)
        return np.concatenate([j1, e1, np.asarray(r2, dtype=float), np.asarray(v2, dtype=float)])

    def _hamiltonian(self, y, p):
        # Kinetic and Kepler energy of the outer orbit plus the averaged interaction.
        G, m0, m1, m2 = (float(p[k]) for k in range(4))
        M = m0 + m1 + m2
        mu2 = (m0 + m1) * m2 / M
        kepler = 0.5 * mu2 * _dot(y[9:12], y[9:12]) - G * M * mu2 / math.sqrt(_dot(y[6:9], y[6:9]))
        return kepler + singly_averaged_potential(y, p, self.octupole, self.relativity, self.oblate)

    @staticmethod
    def angular_momentum(y, p):
        """Total angular momentum Lambda1 j1 + mu2 r2 x v2."""
        G, m0, m1, m2, a1 = (float(p[k]) for k in range(5))
        M12 = m0 + m1
        M = M12 + m2
        lam1 = m0 * m1 / M12 * math.sqrt(G * M12 * a1)
        y = np.asarray(y, dtype=float)
        return lam1 * y[0:3] + M12 * m2 / M * np.cross(y[6:9], y[9:12])
