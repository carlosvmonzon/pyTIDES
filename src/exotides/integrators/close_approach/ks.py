"""
exotides/integrators/close_approach/ks.py

Kustaanheimo-Stiefel (KS) regularisation of one pair of an N-body system,
for close or extremely eccentric pairs (an inner binary at the peak of a
von Zeipel-Lidov-Kozai cycle, 1 - e ~ 1e-5, or a head-on collision orbit).

The relative vector of the pair, r = x_j - x_i, is written through a
4-vector u as r = L(u) u (first three components), |r| = u.u, with the
fictitious time s of dt = |r| ds. With w = du/ds, the Kepler energy of the
pair per unit reduced mass E = |v|^2/2 - G (m_i + m_j)/|r| and the
perturbing acceleration P of the pair (the acceleration of x_j - x_i caused
by the other bodies),

    u' = w,      w' = (E/2) u + (|r|/2) L(u)^T P,
    E' = 2 w . L(u)^T P,      t' = |r|,

and the velocity is v = (2/|r|) L(u) w (Stiefel & Scheifele 1971). Without
perturbations u is a harmonic oscillator: nothing is singular at r = 0, and
the series converge uniformly along the orbit however eccentric it is. The
barycentre of the pair and the other bodies are integrated in barycentric
Cartesian coordinates in the same fictitious time (X' = |r| V,
V' = |r| A). The state is

    [u (4), w (4), E, t, X (3 m), V (3 m)],

m = N - 1 "outer" particles: the barycentre of the pair first, then the
other bodies in increasing index. The integration keeps the bilinear
relation u4 w1 - u3 w2 + u2 w3 - u1 w4 = 0 of the initial conditions to
round-off.

Output is at physical times, as for the Sundman transformation
(exotides/integrators/close_approach/sundman.py), and in the usual barycentric layout. Newtonian
point masses only.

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

import numpy as np

from ...generic import make_mincseries
from .sundman import integrate_physical_time


def _L_u(u, a):
    """First three components of L(u) a."""
    return [u[0] * a[0] - u[1] * a[1] - u[2] * a[2] + u[3] * a[3],
            u[1] * a[0] + u[0] * a[1] - u[3] * a[2] - u[2] * a[3],
            u[2] * a[0] + u[3] * a[1] + u[0] * a[2] + u[1] * a[3]]


def _LT_u(u, P):
    """L(u)^T (P1, P2, P3, 0)."""
    return [u[0] * P[0] + u[1] * P[1] + u[2] * P[2],
            -u[1] * P[0] + u[0] * P[1] + u[3] * P[2],
            -u[2] * P[0] - u[3] * P[1] + u[0] * P[2],
            u[3] * P[0] - u[2] * P[1] + u[1] * P[2]]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def ks_from_cartesian(r, v):
    """``(u, w)`` of a relative position and velocity (``w = du/ds`` for dt = |r| ds)."""
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    norm = float(np.linalg.norm(r))
    if norm == 0.0:
        raise ValueError("the regularised pair starts at zero separation")
    if r[0] >= 0.0:
        u1 = math.sqrt(0.5 * (norm + r[0]))
        u = np.array([u1, r[1] / (2.0 * u1), r[2] / (2.0 * u1), 0.0])
    else:
        u2 = math.sqrt(0.5 * (norm - r[0]))
        u = np.array([r[1] / (2.0 * u2), u2, 0.0, r[2] / (2.0 * u2)])
    w = 0.5 * np.array(_LT_u(u, v))
    return u, w


def cartesian_from_ks(u, w):
    """Relative position and velocity of ``(u, w)``."""
    u = np.asarray(u, dtype=float)
    w = np.asarray(w, dtype=float)
    norm = float(u @ u)
    return np.array(_L_u(u, u)), (2.0 / norm) * np.array(_L_u(u, w))


class KSRegularizedSystem:
    """
    N-body problem with the pair ``pair`` KS-regularised (module docstring),
    traced once.

    Parameters
    ----------
    n_bodies : int
    pair : (int, int)
        The regularised pair (i, j); the relative vector is x_j - x_i.
    use_numba : bool, "scalar", "vectorized" or None
        Passed to ``make_mincseries``.

    The parameter vector is the N-body one, ``[G, m_0, ..., m_{N-1}]``.
    """

    def __init__(self, n_bodies, pair=(0, 1), use_numba=None):
        i, j = pair
        if not (0 <= i < n_bodies and 0 <= j < n_bodies) or i == j:
            raise ValueError(f"pair {pair} is not a pair of different bodies among {n_bodies}")
        self.n_bodies = n_bodies
        self.pair = (i, j)
        self.others = [k for k in range(n_bodies) if k not in (i, j)]
        self.m = n_bodies - 1
        self.n_total = 10 + 6 * self.m
        self.t_index = 9
        self.npar = 1 + n_bodies
        self.mincseries = make_mincseries(self._rhs, self.n_total, self.npar, use_numba=use_numba)
        self.last_run_stats = {}

    # ---- equations of motion -------------------------------------------------

    def _rhs(self, s, Y, p):
        i, j = self.pair
        m = self.m
        G = p[0]
        mass = [p[1 + k] for k in range(self.n_bodies)]
        mi, mj = mass[i], mass[j]
        Mp = mi + mj
        u, w, E = Y[0:4], Y[4:8], Y[8]
        X = [Y[10 + 3 * a:13 + 3 * a] for a in range(m)]
        V = [Y[10 + 3 * m + 3 * a:13 + 3 * m + 3 * a] for a in range(m)]
        r = u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3]
        rel = _L_u(u, u)
        C = X[0]
        xi = [C[c] - (mj / Mp) * rel[c] for c in range(3)]
        xj = [C[c] + (mi / Mp) * rel[c] for c in range(3)]
        pos = {i: xi, j: xj}
        for a, k in enumerate(self.others):
            pos[k] = X[a + 1]

        # Accelerations of every body except the mutual force of the pair,
        # each pair of bodies evaluated once.
        acc = {k: [0.0, 0.0, 0.0] for k in range(self.n_bodies)}
        for a in range(self.n_bodies):
            for b in range(a + 1, self.n_bodies):
                if {a, b} == {i, j}:
                    continue
                d = [pos[b][c] - pos[a][c] for c in range(3)]
                q = _dot(d, d) ** -1.5
                for c in range(3):
                    f = G * q * d[c]
                    acc[a][c] = acc[a][c] + mass[b] * f
                    acc[b][c] = acc[b][c] - mass[a] * f

        P = [acc[j][c] - acc[i][c] for c in range(3)]
        A = [[(mi * acc[i][c] + mj * acc[j][c]) / Mp for c in range(3)]]
        A += [acc[k] for k in self.others]

        LtP = _LT_u(u, P)
        out = list(w)
        out += [0.5 * E * u[k] + 0.5 * r * LtP[k] for k in range(4)]
        out += [2.0 * (w[0] * LtP[0] + w[1] * LtP[1] + w[2] * LtP[2] + w[3] * LtP[3]), r]
        for a in range(m):
            out += [r * V[a][c] for c in range(3)]
        for a in range(m):
            out += [r * A[a][c] for c in range(3)]
        return out

    # ---- coordinates ---------------------------------------------------------

    def to_ks(self, state, p, t=0.0):
        """KS state of a barycentric N-body state ``[x, y, z, vx, vy, vz]`` per body at time ``t``."""
        state = np.asarray(state, dtype=float)
        i, j = self.pair
        G = float(p[0])
        mass = np.asarray(p[1:1 + self.n_bodies], dtype=float)
        mi, mj = mass[i], mass[j]
        Mp = mi + mj
        xi, vi = state[6 * i:6 * i + 3], state[6 * i + 3:6 * i + 6]
        xj, vj = state[6 * j:6 * j + 3], state[6 * j + 3:6 * j + 6]
        u, w = ks_from_cartesian(xj - xi, vj - vi)
        E = 0.5 * float((vj - vi) @ (vj - vi)) - G * Mp / float(np.linalg.norm(xj - xi))
        X = [(mi * xi + mj * xj) / Mp] + [state[6 * k:6 * k + 3] for k in self.others]
        V = [(mi * vi + mj * vj) / Mp] + [state[6 * k + 3:6 * k + 6] for k in self.others]
        return np.concatenate([u, w, [E, float(t)], *X, *V])

    def to_cartesian(self, Y, p):
        """Barycentric N-body state(s) of KS state(s) (one row per state)."""
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        i, j = self.pair
        m = self.m
        mass = np.asarray(p[1:1 + self.n_bodies], dtype=float)
        mi, mj = mass[i], mass[j]
        Mp = mi + mj
        out = np.empty((len(Y), 6 * self.n_bodies))
        for row, y in enumerate(Y):
            rel, vrel = cartesian_from_ks(y[0:4], y[4:8])
            C, VC = y[10:13], y[10 + 3 * m:13 + 3 * m]
            out[row, 6 * i:6 * i + 3] = C - (mj / Mp) * rel
            out[row, 6 * j:6 * j + 3] = C + (mi / Mp) * rel
            out[row, 6 * i + 3:6 * i + 6] = VC - (mj / Mp) * vrel
            out[row, 6 * j + 3:6 * j + 6] = VC + (mi / Mp) * vrel
            for a, k in enumerate(self.others, start=1):
                out[row, 6 * k:6 * k + 3] = y[10 + 3 * a:13 + 3 * a]
                out[row, 6 * k + 3:6 * k + 6] = y[10 + 3 * m + 3 * a:13 + 3 * m + 3 * a]
        return out

    @staticmethod
    def bilinear(Y):
        """The KS bilinear relation u4 w1 - u3 w2 + u2 w3 - u1 w4 (zero along exact solutions)."""
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        return Y[:, 3] * Y[:, 4] - Y[:, 2] * Y[:, 5] + Y[:, 1] * Y[:, 6] - Y[:, 0] * Y[:, 7]

    # ---- integration ---------------------------------------------------------

    def default_error_groups(self):
        """u, w, E, t, then one group per outer position and velocity vector."""
        groups = [[0, 1, 2, 3], [4, 5, 6, 7], [8], [9]]
        groups += [[10 + 3 * a + c for c in range(3)] for a in range(2 * self.m)]
        return groups

    def integrate(self, v_init, p, tini, tend, dt, return_ks=False, **solver_kwargs):
        """
        Integrate a barycentric N-body state from physical time ``tini`` to
        ``tend``, output every ``dt`` (a whole number of output steps,
        either sign). ``solver_kwargs`` go to ``TidesSolver``
        (``default_error_groups`` unless ``error_groups`` is given).

        Returns ``(t, states)`` in the barycentric layout, and the KS states
        as well with ``return_ks=True``.
        """
        if "error_groups" not in solver_kwargs:
            solver_kwargs["error_groups"] = self.default_error_groups()
        Y0 = self.to_ks(v_init, p, tini)
        times, Y, self.last_run_stats = integrate_physical_time(
            self.mincseries, self.n_total, self.t_index, self.npar, Y0, p, tini, tend, dt, **solver_kwargs)
        states = self.to_cartesian(Y, p)
        return (times, states, Y) if return_ks else (times, states)
