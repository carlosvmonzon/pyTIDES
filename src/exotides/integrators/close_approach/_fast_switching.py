"""
exotides/integrators/close_approach/_fast_switching.py

Compiled loop of ``KSSwitchingIntegrator`` (switching.py, which explains the
method): the KS series of one pair, the step size, the changes of variables,
the choice of the pair and the integration with output on a grid.

``ks_core`` is the recurrence that ``KSRegularizedSystem`` obtains by tracing
its equations, written out with the pairs of bodies in the innermost loops.
Everything here takes G = 1: the caller passes G m as the masses. The bodies
are reordered so that the regularised pair is always (0, 1). This module
needs Numba; switching.py imports it only when an integrator is created.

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
from numba import njit

from ..._fast_nbody import _fast_newtonian_core
from .ks import _L_u, _LT_u

L_u, LT_u = njit(_L_u), njit(_LT_u)

#: Status returned by ``integrate_grid``.
DONE, TOO_MANY_STEPS, NOT_FINITE = range(3)


# ---- series ------------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def ks_core(U, S, A, F, L, R, D, R2, R3, order, m, pi, pj):
    """
    Taylor coefficients in s, up to ``order``. ``U[o]`` = (u, w, E, t) and
    ``S[o, component, particle]``, whose particle 0 is the barycentre of the pair
    and k - 1 the body k; both hold the state in ``U[0]`` and ``S[0]``. The others
    are work arrays: accelerations of the particles (A), perturbation F, L(u)^T F,
    r, and those of the pairs ``pi, pj`` (all but the regularised one).
    """
    n = len(m)
    M = m[0] + m[1]
    f0 = m[1] / M
    f1 = m[0] / M
    P = len(pi)
    B = np.empty((3, n))
    acc = np.empty((3, n))
    q = np.empty(P)
    rel = np.empty(3)
    for i in range(order):
        r = x = y = z = 0.0
        for j in range(i + 1):
            a = U[j]
            b = U[i - j]
            r += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
            x += a[0] * b[0] - a[1] * b[1] - a[2] * b[2] + a[3] * b[3]
            y += a[0] * b[1] - a[2] * b[3]
            z += a[0] * b[2] + a[1] * b[3]
        R[i] = r
        rel[0] = x
        rel[1] = 2 * y
        rel[2] = 2 * z
        for c in range(3):
            B[c, 0] = S[i, c, 0] - f0 * rel[c]
            B[c, 1] = S[i, c, 0] + f1 * rel[c]
            for k in range(2, n):
                B[c, k] = S[i, c, k - 1]
            for p in range(P):
                D[i, c, p] = B[c, pj[p]] - B[c, pi[p]]
        r2 = R2[i]
        r3 = R3[i]
        r2[:] = 0.0
        for j in range(i + 1):
            for c in range(3):
                a = D[j, c]
                b = D[i - j, c]
                for p in range(P):
                    r2[p] += a[p] * b[p]
        if i == 0:
            for p in range(P):
                r3[p] = 1 / (r2[p] * math.sqrt(r2[p]))
        else:
            r3[:] = 0.0
            for j in range(i):
                w = -1.5 * (i - j) - j
                a = R3[j]
                b = R2[i - j]
                for p in range(P):
                    r3[p] += w * a[p] * b[p]
            for p in range(P):
                r3[p] /= i * R2[0, p]
        acc[:] = 0.0
        for c in range(3):
            q[:] = 0.0
            for j in range(i + 1):
                a = D[j, c]
                b = R3[i - j]
                for p in range(P):
                    q[p] += a[p] * b[p]
            for p in range(P):
                acc[c, pi[p]] += m[pj[p]] * q[p]
                acc[c, pj[p]] -= m[pi[p]] * q[p]
            F[i, c] = acc[c, 1] - acc[c, 0]
            A[i, c, 0] = f1 * acc[c, 0] + f0 * acc[c, 1]
            for k in range(2, n):
                A[i, c, k - 1] = acc[c, k]
        l0 = l1 = l2 = l3 = 0.0
        for j in range(i + 1):
            a = U[j]
            b = F[i - j]
            l0 += a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
            l1 += -a[1] * b[0] + a[0] * b[1] + a[3] * b[2]
            l2 += -a[2] * b[0] - a[3] * b[1] + a[0] * b[2]
            l3 += a[3] * b[0] - a[2] * b[1] + a[1] * b[2]
        L[i, 0] = l0
        L[i, 1] = l1
        L[i, 2] = l2
        L[i, 3] = l3
        o = i + 1
        for c in range(4):
            w = 0.0
            for j in range(o):
                w += U[j, 8] * U[i - j, c] + R[j] * L[i - j, c]
            U[o, c] = U[i, 4 + c] / o
            U[o, 4 + c] = 0.5 * w / o
        w = 0.0
        for j in range(o):
            for c in range(4):
                w += U[j, 4 + c] * L[i - j, c]
        U[o, 8] = 2 * w / o
        U[o, 9] = r / o
        S[o] = 0.0
        for j in range(o):
            w = R[j] / o
            for c in range(3):
                for k in range(n - 1):
                    S[o, c, k] += w * S[i - j, 3 + c, k]
                    S[o, 3 + c, k] += w * A[i - j, c, k]


@njit(cache=True, error_model="numpy")
def step_size(x1, x2, order, hprev):
    """Jorba-Zou step from the ratios of the last two coefficients (TidesSolver, 'original')."""
    h = min(x1 ** (-1 / (order - 1)), x2 ** (-1 / order))
    if hprev > 0:
        h = min(max(h, 0.01 * hprev), 100 * hprev)
    return 0.95 * h


@njit(cache=True, error_model="numpy")
def vector_ratios(S, order, tolrel, tolabs, before):
    """Size of the last two coefficients over the tolerance, one error group per position and velocity vector."""
    x1 = x2 = 0.0
    for g in range(2):
        for i in range(S.shape[2]):
            c0 = max(abs(S[0, 3 * g, i]), abs(S[0, 3 * g + 1, i]), abs(S[0, 3 * g + 2, i]))
            c1 = max(abs(S[order - 1, 3 * g, i]), abs(S[order - 1, 3 * g + 1, i]), abs(S[order - 1, 3 * g + 2, i]))
            c2 = max(abs(S[order, 3 * g, i]), abs(S[order, 3 * g + 1, i]), abs(S[order, 3 * g + 2, i]))
            tg = tolabs + max(c0, before[g, i]) * tolrel
            before[g, i] = c0
            x1 = max(x1, c1 / tg)
            x2 = max(x2, c2 / tg)
    return x1, x2


@njit(cache=True, error_model="numpy")
def ks_step_size(U, S, order, tolrel, tolabs, hprev):
    """Step in s: groups u, w, E, t and every outer vector, as in KSRegularizedSystem."""
    x1, x2 = vector_ratios(S, order, tolrel, tolabs, np.zeros((2, S.shape[2])))
    for lo, hi in ((0, 4), (4, 8), (8, 9), (9, 10)):
        c0 = c1 = c2 = 0.0
        for c in range(lo, hi):
            c0 = max(c0, abs(U[0, c]))
            c1 = max(c1, abs(U[order - 1, c]))
            c2 = max(c2, abs(U[order, c]))
        tg = tolabs + c0 * tolrel
        x1 = max(x1, c1 / tg)
        x2 = max(x2, c2 / tg)
    return step_size(x1, x2, order, hprev)


@njit(cache=True, error_model="numpy")
def advance(C, comp, order, h, out, last):
    """``out`` = series ``C`` at ``h`` with the compensation ``comp``, renewed if it is the last evaluation of the step."""
    c0 = C[0].ravel()
    e = comp.ravel()
    z = out.ravel()
    w = C[order].ravel() * h
    for o in range(order - 1, 0, -1):
        c = C[o].ravel()
        for i in range(len(w)):
            w[i] = h * (w[i] + c[i])
    for i in range(len(w)):
        d = w[i] + e[i]
        z[i] = c0[i] + d
        if last:
            e[i] = (c0[i] - z[i]) + d


@njit(cache=True, error_model="numpy")
def time_to_s(U, order, h, t):
    """s of the physical time ``t`` within a step of length ``h`` (t(s) grows): Newton inside a bracket."""
    lo, hi = 0.0, h
    target = t - U[0, 9]
    s = min(h, target / max(U[1, 9], 1e-300))
    for _ in range(60):
        f = d = 0.0
        for o in range(order, 0, -1):
            f = f * s + U[o, 9]
            d = d * s + o * U[o, 9]
        f = f * s - target
        if f > 0:
            hi = s
        else:
            lo = s
        new = s - f / d if d > 0 else 0.5 * (lo + hi)
        if not lo < new < hi:
            new = 0.5 * (lo + hi)
        if abs(new - s) <= 4e-16 * h:
            return new
        s = new
    return s


# ---- changes of variables ----------------------------------------------------

@njit(cache=True, error_model="numpy")
def to_ks(Y, m, i, j, t, U, S, perm, mp):
    """Cartesian ``Y[component, body]`` to KS for the pair (i, j): fills ``U[0]``, ``S[0]``, ``perm`` and ``mp``."""
    n = len(m)
    perm[0] = i
    perm[1] = j
    p = 2
    for k in range(n):
        if k != i and k != j:
            perm[p] = k
            p += 1
    for k in range(n):
        mp[k] = m[perm[k]]
    M = m[i] + m[j]
    x = np.empty(3)
    v = np.empty(3)
    for c in range(3):
        x[c] = Y[c, j] - Y[c, i]
        v[c] = Y[3 + c, j] - Y[3 + c, i]
    r = math.sqrt(x[0] ** 2 + x[1] ** 2 + x[2] ** 2)
    u = U[0]
    if x[0] >= 0:
        a = math.sqrt(0.5 * (r + x[0]))
        u[0] = a
        u[1] = x[1] / (2 * a)
        u[2] = x[2] / (2 * a)
        u[3] = 0.0
    else:
        a = math.sqrt(0.5 * (r - x[0]))
        u[0] = x[1] / (2 * a)
        u[1] = a
        u[2] = 0.0
        u[3] = x[2] / (2 * a)
    w = LT_u(u, v)
    for c in range(4):
        u[4 + c] = 0.5 * w[c]
    u[8] = 0.5 * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) - M / r
    u[9] = t
    for c in range(6):
        S[0, c, 0] = (m[i] * Y[c, i] + m[j] * Y[c, j]) / M
        for k in range(2, n):
            S[0, c, k - 1] = Y[c, perm[k]]


@njit(cache=True, error_model="numpy")
def to_cartesian(u, X, perm, mp, Y):
    """Fills ``Y[component, body]`` from ``u`` = (u, w, E, t) and the outer particles ``X``."""
    n = len(mp)
    M = mp[0] + mp[1]
    rel = np.empty(6)
    rel[0] = u[0] ** 2 - u[1] ** 2 - u[2] ** 2 + u[3] ** 2
    rel[1] = 2 * (u[0] * u[1] - u[2] * u[3])
    rel[2] = 2 * (u[0] * u[2] + u[1] * u[3])
    f = 2 / (u[0] ** 2 + u[1] ** 2 + u[2] ** 2 + u[3] ** 2)
    w = L_u(u, u[4:8])
    for c in range(3):
        rel[3 + c] = f * w[c]
    for c in range(6):
        Y[c, perm[0]] = X[c, 0] - mp[1] / M * rel[c]
        Y[c, perm[1]] = X[c, 0] + mp[0] / M * rel[c]
        for k in range(2, n):
            Y[c, perm[k]] = X[c, k - 1]


# ---- choice of the pair ------------------------------------------------------

@njit(cache=True, error_model="numpy")
def choose_pair(Y, m, i0, j0, enter, leave):
    """The pair to regularise next, given the current one (-1, -1 if none); see switching.py."""
    n = len(m)
    t1 = t2 = np.inf            # smallest and second smallest tau^2
    i = j = -1
    t0 = np.inf
    ready = ready0 = True
    for a in range(n):
        for b in range(a + 1, n):
            d2 = v2 = 0.0
            for c in range(3):
                d2 += (Y[c, a] - Y[c, b]) ** 2
                v2 += (Y[3 + c, a] - Y[3 + c, b]) ** 2
            d = math.sqrt(d2)
            M = m[a] + m[b]
            e = 0.5 * v2 - M / d
            size = -0.5 * M / e if e < 0 else np.inf
            far = not (e < 0 and d < 0.5 * size)
            tau2 = min(d, size) ** 3 / M
            if a == i0 and b == j0:
                t0 = tau2
                ready0 = far
            if tau2 < t1:
                t2 = t1
                t1 = tau2
                i = a
                j = b
                ready = far
            elif tau2 < t2:
                t2 = tau2
    if i0 >= 0:
        if (i == i0 and j == j0) or not (ready0 and ready and t1 < leave ** 2 * t0):
            return i0, j0
    if ready and t1 < enter ** 2 * t2:
        return i, j
    return -1, -1


# ---- integration -------------------------------------------------------------

@njit(cache=True, error_model="numpy")
def integrate_grid(y0, m, dt, n_out, order, tolrel, tolabs, enter, leave, max_steps):
    """
    States at ``k dt`` (k = 0, ..., ``n_out``, ``dt`` > 0) of the state ``y0``
    ([x, y, z, vx, vy, vz] per body) at t = 0. The outputs come from the series
    of the step that contains them, so they do not change the steps.

    Returns the states, the switches as rows (t, i, j), with i = j = -1 for
    Cartesian coordinates, the counts [Cartesian steps, KS steps], the time
    spent with a regularised pair, the status and the time reached.
    """
    n = len(m)
    P = n * (n - 1) // 2
    pi = np.empty(P, dtype=np.int64)
    pj = np.empty(P, dtype=np.int64)
    p = 0
    for a in range(n):
        for b in range(a + 1, n):       # (0, 1) comes first: the KS pairs are the rest
            pi[p] = a
            pj[p] = b
            p += 1
    S = np.zeros((order + 1, 6, n))
    D = np.zeros((order, 3, P)); R2 = np.zeros((order, P)); R3 = np.zeros((order, P))
    U = np.zeros((order + 1, 10)); X = np.zeros((order + 1, 6, n - 1)); A = np.zeros((order, 3, n - 1))
    F = np.zeros((order, 3)); L = np.zeros((order, 4)); R = np.zeros(order)
    Dk = np.zeros((order, 3, P - 1)); R2k = np.zeros((order, P - 1)); R3k = np.zeros((order, P - 1))
    perm = np.empty(n, dtype=np.int64)
    mp = np.empty(n)
    Y = np.empty((6, n)); Z = np.empty((6, n)); u = np.empty(10); x = np.empty((6, n - 1))
    comp = np.zeros((6, n)); cu = np.zeros(10); cx = np.zeros((6, n - 1))
    before = np.zeros((2, n))
    states = np.full((n_out + 1, 6 * n), np.nan)
    states[0] = y0
    for i in range(n):
        for c in range(6):
            Y[c, i] = y0[6 * i + c]
    switches = np.empty((64, 3))
    n_switches = 0
    count = np.zeros(2, dtype=np.int64)
    t = hprev = ks_time = 0.0
    i0 = j0 = -1
    k = 1                               # next output
    while True:
        if count[0] + count[1] >= max_steps:
            return states, switches[:n_switches], count, ks_time, TOO_MANY_STEPS, t
        i, j = choose_pair(Y, m, i0, j0, enter, leave)
        if i != i0 or j != j0:
            if n_switches == len(switches):
                more = np.empty((2 * n_switches, 3))
                more[:n_switches] = switches
                switches = more
            switches[n_switches, 0] = t
            switches[n_switches, 1] = i
            switches[n_switches, 2] = j
            n_switches += 1
            hprev = 0.0
            if i >= 0:
                to_ks(Y, m, i, j, t, U, X, perm, mp)
                cu[:] = 0.0
                cx[:] = 0.0
            else:
                comp[:] = 0.0
                before[:] = 0.0
            i0, j0 = i, j
        if i0 < 0:
            count[0] += 1
            S[0] = Y
            _fast_newtonian_core(S, D, R2, R3, order, m, pi, pj)
            x1, x2 = vector_ratios(S, order, tolrel, tolabs, before)
            h = hprev = step_size(x1, x2, order, hprev)
            end = t + h
        else:
            count[1] += 1
            ks_core(U, X, A, F, L, R, Dk, R2k, R3k, order, mp, pi[1:], pj[1:])
            h = hprev = ks_step_size(U, X, order, tolrel, tolabs, hprev)
            advance(U, cu, order, h, u, False)
            end = u[9]
        while k <= n_out and k * dt <= end:
            if i0 < 0:
                advance(S, comp, order, k * dt - t, Z, False)
            else:
                s = time_to_s(U, order, h, k * dt)
                advance(U, cu, order, s, u, False)
                advance(X, cx, order, s, x, False)
                to_cartesian(u, x, perm, mp, Z)
            for a in range(n):
                for c in range(6):
                    states[k, 6 * a + c] = Z[c, a]
            k += 1
        if k > n_out:
            if i0 >= 0:
                ks_time += n_out * dt - t
            return states, switches[:n_switches], count, ks_time, DONE, n_out * dt
        if i0 < 0:
            advance(S, comp, order, h, Z, True)
            Y[:] = Z
            t = end
        else:
            advance(U, cu, order, h, u, True)
            advance(X, cx, order, h, x, True)
            U[0] = u
            X[0] = x
            ks_time += u[9] - t
            t = u[9]
            to_cartesian(u, x, perm, mp, Y)
        if not np.all(np.isfinite(Y[:3])):
            return states, switches[:n_switches], count, ks_time, NOT_FINITE, t
