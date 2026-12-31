"""
exotides/jacobi.py

Hierarchical Jacobi coordinates for integrating N-body hierarchies.

Why
---
In barycentric coordinates the orbit of a tight inner pair (a moon around
its planet, a close binary inside a triple) is the difference of two large
position vectors. The error control of ``TidesSolver`` then measures it
against the size of the whole system, and rounding errors of the size of the
outer orbit go into every step: over many short inner periods the inner
orbit drifts. In Jacobi coordinates the inner orbit is a state vector of its
own, so with one error-control group per vector
(``TidesSolver(error_groups=...)``) it is integrated with relative accuracy
on its own scale, and no barycentric subtraction is ever made.

Coordinates
-----------
The hierarchy is a binary tree: every internal node is an orbit joining an
``inner`` subsystem and an ``outer`` one (exotides.orbital.HierarchicalSystem
builds the same tree, ``_build_subsystems``). For N bodies the state holds N
vectors, packed like exotides.nbody.pack_state (position then velocity,
six values per vector):

- vector 0: the barycentre, ``w_0 = sum_b m_b x_b / M`` (constant velocity
  with Newtonian gravity);
- vector k = 1..N-1: the k-th orbit, ``w_k = X_outer - X_inner``, the
  relative position of the barycentres of its two subsystems.

Orbits are numbered in the order of the tree given (innermost first for a
``HierarchicalSystem``). The inverse map is exact and sparse:
``x_b = w_0 + sum_k c_bk w_k`` with ``c_bk = -M_outer/M`` if b is in the
inner subsystem of orbit k, ``+M_inner/M`` if it is in the outer one, and 0
otherwise (M = M_inner + M_outer).

Equations of motion
-------------------
The separation of every pair (i, j), ``d_ij = x_j - x_i``, is a combination
of the Jacobi vectors with coefficients ``D[pair, k] = c_jk - c_ik``, built
exactly: +-1 for the orbit that separates the two bodies, 0 for orbits that
contain both on the same side. The Newtonian accelerations of the Jacobi
vectors are ``dv_k/dt = sum_pair C[k, pair] d_ij / r_ij^3`` with
``C[k, pair] = G (A[k, i] m_j - A[k, j] m_i)``, A being the forward map
(``w = A x``); for a two-body orbit this is the Kepler term
``-G (m_i + m_j) w_k / r^3`` plus the tidal terms of the other bodies.
``make_jacobi_mincseries`` (below) integrates these equations.

Other physics
-------------
``exotides.forces.make_nbody_mincseries(..., orbits=transform.orbits)``
traces the same equations with any of the other terms of
exotides/forces.py: 1PN ("pn", "eih"), J2 and user forces
(``exotides.forces.jacobi_nbody_rhs``). The Newtonian part is the one
above; the other terms are computed for the bodies, from the same pair
separations (the barycentric velocities, and the positions for user forces,
are rebuilt from the Jacobi vectors), and mapped to the Jacobi vectors with
A -- the barycentre included, which these terms can accelerate. The
template API (``coordinates="jacobi"`` in exotides/hierarchy.py) chooses
between the two generators.

Cost
----
The step size is set by the fastest orbit in either set of coordinates, so
the number of steps and the cost per step are about the same as in
barycentric coordinates: what changes is the accuracy. In a triple with an
inner binary 800 times faster than the outer orbit, at tolerance 1e-15 (one
outer orbit, ~19400 steps in both), the energy is conserved 20 times better
(40 times with the inner companion oblate) and the inner orbit comes back
40-70 times closer to its initial state after integrating forwards and
backwards; at tolerance 1e-12, where truncation dominates, the two are
equivalent.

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

from .core import HAS_GMPY2, gmpy2, keep_mpfr, state_context, vector_error_groups
from . import _fast_nbody


# ---------------------------------------------------------------------------
# Tree
# ---------------------------------------------------------------------------

def orbits_from_tree(tree):
    """
    Orbits of a hierarchy given as nested pairs, e.g. ``((0, 1), 2)`` for a
    binary (0, 1) orbited by body 2, or ``((0, 1), (2, 3))`` for a 2+2
    quadruple. Returns a tuple of ``(inner_bodies, outer_bodies)`` (tuples
    of body indices), innermost first (post-order), and the number of
    bodies. Body indices must be 0..N-1, each used once.
    """
    orbits = []

    def walk(node):
        if isinstance(node, (int, np.integer)):
            return (int(node),)
        if not isinstance(node, (tuple, list)) or len(node) != 2:
            raise ValueError(f"every node of a Jacobi tree is a body index or a pair of nodes, got {node!r}")
        inner = walk(node[0])
        outer = walk(node[1])
        orbits.append((inner, outer))
        return inner + outer

    bodies = walk(tree)
    n = len(bodies)
    if sorted(bodies) != list(range(n)):
        raise ValueError(f"a Jacobi tree must use each body index 0..N-1 once, got {sorted(bodies)}")
    return tuple(orbits), n


def orbits_from_system(system, ordered_nodes):
    """
    Orbits of an ``exotides.orbital.HierarchicalSystem`` (after
    ``generate()``), with body indices in the order of ``ordered_nodes``
    (the state order ``generate`` returns), innermost first.
    """
    index = {node.name: i for i, node in enumerate(ordered_nodes)}
    orbits = []

    def walk(sub):
        if sub.inner is None:
            return
        walk(sub.inner)
        walk(sub.outer)
        orbits.append((tuple(index[b.name] for b in sub.inner.bodies),
                       tuple(index[b.name] for b in sub.outer.bodies)))

    # Post-order: every orbit comes after the orbits inside its two parts.
    walk(system._build_subsystems())
    return tuple(orbits)


# ---------------------------------------------------------------------------
# Transformation
# ---------------------------------------------------------------------------

def _check_orbits(orbits, n):
    """Raise ``ValueError`` unless ``orbits`` (in any order) are those of a binary tree of ``n`` bodies."""
    if len(orbits) != n - 1:
        raise ValueError(f"{n} bodies need {n - 1} orbits, got {len(orbits)}")
    # Every subsystem of several bodies, the whole included, is split by one
    # orbit into its two parts.
    split = {frozenset(inner) | frozenset(outer): (inner, outer) for inner, outer in orbits}
    pending = [frozenset(range(n))]
    while pending:
        bodies = pending.pop()
        if len(bodies) == 1:
            continue
        inner, outer = split.get(bodies, ((), ()))
        if not inner or not outer or len(inner) + len(outer) != len(bodies):
            raise ValueError(f"the orbits {orbits} are not those of a binary tree of {n} bodies: "
                             f"none splits the bodies {sorted(bodies)} in two")
        pending += [frozenset(inner), frozenset(outer)]


def jacobi_matrices(masses, orbits):
    """
    The matrices of the transformation for the given masses and orbits, as
    nested lists: ``A`` (w = A x), ``Ainv`` (x = Ainv w), ``D`` (pair
    separations ``x_j - x_i = sum_k D[pair][k] w_k``), the list of pairs
    (i, j), i < j, and ``side[(k, b)]`` (-1 or +1: body b in the inner or
    outer subsystem of orbit k; absent if b is not in orbit k).

    Entries fixed by the tree alone are Python ints (0, +-1); the others are
    built from the masses with ``+``, ``-`` and ``/`` only, so the masses may
    be floats, ``gmpy2.mpfr`` or traced values (``make_mincseries``), which
    gives the mass fractions at the working precision.
    """
    n = len(masses)
    _check_orbits(orbits, n)
    m = list(masses)
    total = sum(m[1:], m[0])
    A = [[0] * n for _ in range(n)]
    Ainv = [[0] * n for _ in range(n)]
    for b in range(n):
        A[0][b] = m[b] / total
        Ainv[b][0] = 1
    side = {}
    for k, (inner, outer) in enumerate(orbits, start=1):
        m_in = sum((m[b] for b in inner[1:]), m[inner[0]])
        m_out = sum((m[b] for b in outer[1:]), m[outer[0]])
        m_tot = m_in + m_out
        for b in inner:
            A[k][b] = -m[b] / m_in
            Ainv[b][k] = -m_out / m_tot
            side[k, b] = -1
        for b in outer:
            A[k][b] = m[b] / m_out
            Ainv[b][k] = m_in / m_tot
            side[k, b] = +1

    # Separation coefficients, exact: +-1 at the orbit that separates the
    # pair, 0 where both bodies are on the same side or outside, and
    # c_jk - c_ik (only one of the two nonzero) where only one is inside.
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    D = [[0] * n for _ in pairs]
    for pr, (i, j) in enumerate(pairs):
        for k in range(1, n):
            si, sj = side.get((k, i)), side.get((k, j))
            if si is not None and sj is not None:
                if si != sj:
                    D[pr][k] = 1 if sj > si else -1
            elif sj is not None:
                D[pr][k] = Ainv[j][k]
            elif si is not None:
                D[pr][k] = -Ainv[i][k]
    return A, Ainv, D, pairs, side


class JacobiTransform:
    """
    Linear map between barycentric body coordinates and hierarchical Jacobi
    vectors (module docstring) for given masses.

    Parameters
    ----------
    masses : sequence
        Body masses (float or ``gmpy2.mpfr``; the matrices are built in the
        same type).
    orbits : sequence of (inner_bodies, outer_bodies)
        From ``orbits_from_tree`` or ``orbits_from_system``; N-1 orbits for
        N bodies.

    Attributes
    ----------
    A, Ainv : (N, N) arrays
        ``w = A x`` and ``x = Ainv w`` (one Cartesian component at a time).
    pairs : list of (i, j), i < j
    D : (P, N) array
        Pair separations ``x_j - x_i = sum_k D[pair, k] w_k``.
    """

    def __init__(self, masses, orbits):
        n = len(masses)
        self.n = n
        self.orbits = tuple((tuple(i), tuple(o)) for i, o in orbits)
        self.is_mpfr = HAS_GMPY2 and any(isinstance(m, gmpy2.mpfr) for m in masses)
        self.dtype = object if self.is_mpfr else np.float64
        zero = gmpy2.mpfr(0) if self.is_mpfr else 0.0
        one = gmpy2.mpfr(1) if self.is_mpfr else 1.0
        self.masses = list(masses)
        with state_context(self.masses):
            if self.is_mpfr:
                self.masses = [keep_mpfr(m) for m in self.masses]
                self._precision = gmpy2.get_context().precision
            A, Ainv, D, self.pairs, self.side = jacobi_matrices(self.masses, self.orbits)

        def array(rows):
            out = np.empty((len(rows), n), dtype=self.dtype)
            for r, row in enumerate(rows):
                for c, value in enumerate(row):
                    # Structural entries (Python ints 0, +-1) in the working type.
                    out[r, c] = (zero if value == 0 else value * one) if isinstance(value, int) else value
            return out

        self.A, self.Ainv, self.D = array(A), array(Ainv), array(D)

    def as_mpfr(self):
        """
        The same transform with matrices in ``gmpy2.mpfr`` at the current
        precision (float masses converted with ``exotides.core.to_mpfr``),
        cached; ``self`` if it already is, at that precision or higher.
        """
        if self.is_mpfr and self._precision >= gmpy2.get_context().precision:
            return self
        cached = getattr(self, "_mpfr", None)
        precision = gmpy2.get_context().precision
        if cached is None or cached[0] != precision:
            cached = (precision, JacobiTransform([keep_mpfr(m) for m in self.masses], self.orbits))
            self._mpfr = cached
        return cached[1]

    @classmethod
    def from_tree(cls, masses, tree):
        """Build from nested pairs (``orbits_from_tree``)."""
        orbits, n = orbits_from_tree(tree)
        if n != len(masses):
            raise ValueError(f"the tree has {n} bodies but {len(masses)} masses were given")
        return cls(masses, orbits)

    @classmethod
    def from_system(cls, system, ordered_nodes):
        """Build from a ``HierarchicalSystem`` and its ``generate()`` node order."""
        return cls([node.mass for node in ordered_nodes], orbits_from_system(system, ordered_nodes))

    def acceleration_matrix(self, G):
        """
        ``C[k, pair] = G (A[k, i] m_j - A[k, j] m_i)``; row 0 (barycentre)
        is zero, and so is every entry where both bodies of the pair lie on
        the same side of orbit k (or outside it), exactly: computed, the two
        products can differ by a rounding error, which would leak a fraction
        ~1e-16 of an inner pair's mutual force into the outer orbits.
        """
        n, m = self.n, self.masses
        C = np.empty((n, len(self.pairs)), dtype=self.dtype)
        C.fill(gmpy2.mpfr(0) if self.is_mpfr else 0.0)
        with state_context(m):
            if self.is_mpfr:
                G = keep_mpfr(G)
            for pr, (i, j) in enumerate(self.pairs):
                for k in range(1, n):
                    if self.side.get((k, i)) != self.side.get((k, j)):
                        C[k, pr] = G * (self.A[k, i] * m[j] - self.A[k, j] * m[i])
        return C

    def _apply(self, matrix, state):
        state = np.asarray(state)
        single = state.ndim == 1
        if single:
            state = state[np.newaxis, :]
        steps, nvar = state.shape
        if nvar != 6 * self.n:
            raise ValueError(f"expected states of length {6 * self.n}, got {nvar}")
        vec = state.reshape(steps, self.n, 6)
        dtype = object if (state.dtype == object or matrix.dtype == object) else np.float64
        out = np.empty((steps, self.n, 6), dtype=dtype)
        for r in range(self.n):
            acc = None
            for k in range(self.n):
                coef = matrix[r, k]
                if coef == 0:
                    continue
                term = vec[:, k, :] if coef == 1 else coef * vec[:, k, :]
                acc = term if acc is None else acc + term
            if acc is None:
                acc = 0 * vec[:, 0, :]
            out[:, r, :] = acc
        out = out.reshape(steps, nvar)
        return out[0] if single else out

    def _for_state(self, state):
        # mpfr states are transformed with mpfr matrices, so that the
        # conversion keeps their precision (inside ``state_context``).
        return self.as_mpfr() if np.asarray(state).dtype == object and HAS_GMPY2 else self

    def to_jacobi(self, state):
        """
        Barycentric (or any inertial) state(s), shape (6N,) or (steps, 6N),
        to Jacobi; ``mpfr`` ones at their own precision, whatever the
        current gmpy2 context.
        """
        with state_context(state, self.masses):
            return self._apply(self._for_state(state).A, state)

    def to_barycentric(self, state):
        """Jacobi state(s), shape (6N,) or (steps, 6N), to body coordinates; precision as in ``to_jacobi``."""
        with state_context(state, self.masses):
            return self._apply(self._for_state(state).Ainv, state)

    def error_groups(self):
        """
        One error-control group per Jacobi position and velocity vector, the
        barycentre excluded: with Newtonian gravity it moves uniformly, and
        when it accelerates (1PN corrections, user forces) it does so through
        the bodies' accelerations, on time scales the relative vectors
        already resolve, while its own scale (~0 in the barycentric frame)
        would make a relative tolerance meaningless.
        """
        return vector_error_groups(6 * self.n, size=3, skip=(0, 1))

    def reduced_masses(self):
        """``[M_total, mu_1, ..., mu_{N-1}]``, ``mu_k = M_inner M_outer / (M_inner + M_outer)``."""
        m = self.masses
        with state_context(m):
            out = [sum(m[1:], m[0])]
            for inner, outer in self.orbits:
                m_in = sum((m[b] for b in inner[1:]), m[inner[0]])
                m_out = sum((m[b] for b in outer[1:]), m[outer[0]])
                out.append(m_in * m_out / (m_in + m_out))
        return out

    def energy(self, state, G):
        """
        Total energy computed directly from Jacobi state(s), shape (6N,) or
        (steps, 6N): kinetic energy ``M V_cm^2 / 2 + sum_k mu_k |dw_k/dt|^2 / 2``
        (diagonal in hierarchical Jacobi coordinates) and potential energy
        from the pair separations ``D w``, so that no barycentric
        subtraction degrades a tight inner orbit's contribution. In
        ``gmpy2.mpfr`` if the state or the masses are, at their precision
        whatever the current gmpy2 context.
        """
        with state_context(state, self.masses):
            return self._energy(np.asarray(state), G)

    def _energy(self, state, G):
        single = state.ndim == 1
        if single:
            state = state[np.newaxis, :]
        tr = self._for_state(state)
        vec = state.reshape(len(state), self.n, 6)
        if tr.is_mpfr:
            G = keep_mpfr(G)
        sqrt = (lambda x: np.array([gmpy2.sqrt(e) for e in x], dtype=object)) if tr.is_mpfr else np.sqrt
        energy = 0 * vec[:, 0, 0]
        for k, mu in enumerate(tr.reduced_masses()):
            vel = vec[:, k, 3:6]
            energy = energy + 0.5 * mu * (vel[:, 0] ** 2 + vel[:, 1] ** 2 + vel[:, 2] ** 2)
        m = tr.masses
        for pr, (i, j) in enumerate(tr.pairs):
            d = 0 * vec[:, 0, 0:3]
            for k in range(self.n):
                if tr.D[pr, k] != 0:
                    d = d + tr.D[pr, k] * vec[:, k, 0:3]
            energy = energy - G * m[i] * m[j] / sqrt(d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
        return energy[0] if single else energy


# ---------------------------------------------------------------------------
# Taylor series generator
# ---------------------------------------------------------------------------

def make_jacobi_mincseries(transform, use_numba=None):
    """
    TIDES-compatible Newtonian series generator in the Jacobi coordinates of
    ``transform`` (a ``JacobiTransform``). The parameter vector is the usual
    ``p = [G, m0, ..., mN-1]``, with the masses the transform was built with:
    others raise ``ValueError``, since they change the coordinates too.

    ``use_numba``: ``None`` uses the Numba core for float64 states when Numba
    is installed; ``True`` requires it, and so do ``"scalar"`` and
    ``"vectorized"``, which also pick one of its two cores (same coefficients
    bit by bit; otherwise the faster one for the number of bodies, scalar up
    to 4); ``False``, and ``gmpy2.mpfr`` states,
    use the traced generator of the same equations (``jacobi_nbody_rhs``).
    """
    n = transform.n
    pair_i, pair_j = np.array(transform.pairs, dtype=np.int64).T.copy()
    kin_rows = np.array([0], dtype=np.int64)
    D = np.asarray(transform.D, dtype=np.float64)
    cache = {}

    _fast_nbody.check_core(use_numba)
    if use_numba and not _fast_nbody.HAS_NUMBA:
        raise ValueError(f"use_numba={use_numba!r} requested but numba is not installed")

    def check_masses(p):
        masses = [float(m) for m in p[1:1 + n]]
        expected = [float(m) for m in transform.masses]
        # Up to rounding, as p and the transform may differ in precision.
        if len(masses) != n or any(abs(a - b) > 1e-15 * abs(b) for a, b in zip(masses, expected)):
            raise ValueError(f"the masses in p, {masses}, are not those of the JacobiTransform, {expected}: "
                             "build a transform (and a generator) for each set of masses")

    def coefficients(p):
        """The matrix C of ``acceleration_matrix`` for ``p``, whose masses are checked once per value of p."""
        p = np.asarray(p, dtype=np.float64)
        key = p.tobytes()
        if key not in cache:
            check_masses(p)
            cache[key] = np.asarray(transform.acceleration_matrix(float(p[0])), dtype=np.float64)
        return cache[key]

    def traced(use_numba=None):
        from .forces import make_nbody_mincseries
        return make_nbody_mincseries(n, orbits=transform.orbits, use_numba=use_numba)

    def mincseries(t, v, p, XVAR, ORDER, MO):
        is_mpfr = HAS_GMPY2 and isinstance(v[0], gmpy2.mpfr)
        if len(v) != 6 * n:
            raise ValueError(f"expected a state of length {6 * n}, got {len(v)}")
        if use_numba and is_mpfr:
            raise ValueError(f"use_numba={use_numba!r} is incompatible with gmpy2.mpfr states")
        if is_mpfr or use_numba is False or not _fast_nbody.HAS_NUMBA:
            check_masses(p)
            traced(use_numba=False)(t, v, p, XVAR, ORDER, MO)
            return
        _fast_nbody.run_fast_linear(t, np.asarray(v, dtype=np.float64), XVAR, ORDER, MO,
                                    pair_i, pair_j, D, coefficients(p), kin_rows, use_numba)

    def generator_for(p):
        # The same equations as a traced generator, for TidesSolver(precision="dd").
        check_masses(p)
        return traced()

    mincseries.generator_for = generator_for
    mincseries.transform = transform
    mincseries.nvar = 6 * n
    mincseries.npar = 1 + n
    return mincseries
