"""
exotides/_fast_nbody.py

Numba-accelerated float64-only Newtonian N-body Taylor-coefficient
computation -- functionally identical to
``exotides.nbody._nbody_mincseries_core`` with ``include_pn=False``, but with
the generic mixed-type (float64 vs. gmpy2.mpfr) series-arithmetic helpers
from ``exotides/core.py`` (which branch dynamically on type at every call and
aren't JIT-compatible) replaced by inlined float64-only convolution loops.

Numba is an *optional* dependency (mirrors the existing ``HAS_GMPY2``
pattern in ``exotides/core.py``): if it isn't installed, ``HAS_NUMBA`` is
False and callers fall back to the pure-Python core transparently --
nothing in this module is imported/executed in that case.

Scoped to the plain-Newtonian path only (no 1PN correction) -- that keeps
using the pure-Python core, which can still express any physics choice;
this module exists purely for the common-case speed-up.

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

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

#: Values of ``use_numba`` that name one of the two cores of this module.
CORES = ("scalar", "vectorized")

#: Pairs from which the vectorized core is not slower than the scalar one, in
#: barycentric (4 bodies) and in Jacobi coordinates (5 bodies). Measured with
#: AVX2 (4 doubles per register): fewer pairs hardly fill one.
MIN_PAIRS_VECTORIZED = 6
MIN_PAIRS_VECTORIZED_LINEAR = 10


def check_core(use_numba):
    """Raise ``ValueError`` if ``use_numba`` is a string other than those of ``CORES``."""
    if isinstance(use_numba, str) and use_numba not in CORES:
        raise ValueError(f"use_numba must be None, True, False or one of {CORES}, got {use_numba!r}")


def _use_vectorized(use_numba, pairs, min_pairs):
    """Whether to run the vectorized core: as ``use_numba`` says if it names one, else by the number of pairs."""
    check_core(use_numba)
    if isinstance(use_numba, str):
        return use_numba == "vectorized"
    return pairs >= min_pairs


if HAS_NUMBA:

    @njit(cache=True)
    def _mul_mc(u, v, k):
        w = u[0] * v[k]
        for j in range(1, k + 1):
            w += u[j] * v[k - j]
        return w

    @njit(cache=True)
    def _pow_mc_c(u, c, w, k):
        if k == 0:
            return u[0] ** c
        if u[0] != 0.0:
            ww = c * k * w[0] * u[k]
            for j in range(1, k):
                ww += (c * (k - j) - j) * w[j] * u[k - j]
            return ww / (k * u[0])
        return 0.0

    @njit(cache=True, error_model="numpy")
    def _fast_newtonian_core(S, D, R2, R3INV, ORDER, gm, pair_i, pair_j):
        """
        Newtonian Taylor coefficients of N bodies.

        ``S[i, c, j]`` is the order-i coefficient of component c (x, y, z,
        vx, vy, vz) of body j: order 0 on entry, orders 1..ORDER on return.
        ``D[i, c, pr]``, ``R2[i, pr]`` and ``R3INV[i, pr]`` hold the auxiliary
        series of every pair: d = r_j - r_i, r^2 and r^-3. ``gm`` is G times
        the masses and ``pair_i < pair_j`` the bodies of every pair.

        The pairs are the innermost loop of every convolution, so that the
        compiler processes several at once. The operations on each pair, and
        their order, are those of ``_mul_mc`` and ``_pow_mc_c``: the results
        are the same bit by bit as pair by pair
        (``_fast_newtonian_core_scalar``).
        """
        N = gm.shape[0]
        P = pair_i.shape[0]
        q = np.empty((3, P))
        w = np.empty(P)
        for i in range(ORDER):
            # 1. Auxiliary series of the pairs and the order-i coefficient of
            #    d * r^-3.
            for c in range(3):
                for pr in range(P):
                    D[i, c, pr] = S[i, c, pair_j[pr]] - S[i, c, pair_i[pr]]

            r2 = R2[i]
            r2[:] = 0.0
            for c in range(3):
                u = D[0, c]
                v = D[i, c]
                for pr in range(P):
                    w[pr] = u[pr] * v[pr]
                for j in range(1, i + 1):
                    u = D[j, c]
                    v = D[i - j, c]
                    for pr in range(P):
                        w[pr] += u[pr] * v[pr]
                for pr in range(P):
                    r2[pr] += w[pr]

            r3inv = R3INV[i]
            r2_0 = R2[0]
            if i == 0:
                for pr in range(P):
                    r3inv[pr] = r2_0[pr] ** -1.5
            else:
                u = R3INV[0]
                v = R2[i]
                factor = -1.5 * i
                for pr in range(P):
                    w[pr] = factor * u[pr] * v[pr]
                for j in range(1, i):
                    u = R3INV[j]
                    v = R2[i - j]
                    factor = -1.5 * (i - j) - j
                    for pr in range(P):
                        w[pr] += factor * u[pr] * v[pr]
                for pr in range(P):
                    r3inv[pr] = w[pr] / (i * r2_0[pr]) if r2_0[pr] != 0.0 else 0.0

            for c in range(3):
                qc = q[c]
                u = D[0, c]
                v = R3INV[i]
                for pr in range(P):
                    qc[pr] = u[pr] * v[pr]
                for j in range(1, i + 1):
                    u = D[j, c]
                    v = R3INV[i - j]
                    for pr in range(P):
                        qc[pr] += u[pr] * v[pr]

            # 2. Next-order state: every pair adds its term to both bodies
            #    with opposite signs, each body receiving its terms in
            #    increasing order of the other body's index.
            inext = i + 1
            for c in range(3):
                acc = S[inext, 3 + c]
                acc[:] = 0.0
                for pr in range(P):
                    acc[pair_i[pr]] += gm[pair_j[pr]] * q[c, pr]
                    acc[pair_j[pr]] -= gm[pair_i[pr]] * q[c, pr]
                for j in range(N):
                    S[inext, c, j] = S[i, 3 + c, j] / inext
                    acc[j] /= inext

    @njit(cache=True)
    def _fast_newtonian_core_scalar(X, ORDER, gm, pair_i, pair_j):
        """
        The coefficients of ``_fast_newtonian_core``, bit by bit, one pair
        after another: faster with fewer than ``MIN_PAIRS_VECTORIZED``
        pairs. ``X`` holds one series per row: rows 6j..6j+5 are the position
        and velocity of body j, and from 6N on the auxiliary series, five per
        pair (d, r^2, r^-3).
        """
        N = gm.shape[0]
        P = pair_i.shape[0]
        acc = np.empty((N, 3))
        for i in range(ORDER):
            acc[:, :] = 0.0
            for pr in range(P):
                a = pair_i[pr]
                b = pair_j[pr]
                base = 6 * N + 5 * pr
                for c in range(3):
                    X[base + c, i] = X[6 * b + c, i] - X[6 * a + c, i]
                X[base + 3, i] = (_mul_mc(X[base], X[base], i) + _mul_mc(X[base + 1], X[base + 1], i)
                                  + _mul_mc(X[base + 2], X[base + 2], i))
                X[base + 4, i] = _pow_mc_c(X[base + 3], -1.5, X[base + 4], i)
                for c in range(3):
                    q = _mul_mc(X[base + c], X[base + 4], i)
                    acc[a, c] += gm[b] * q
                    acc[b, c] -= gm[a] * q
            inext = i + 1
            for j in range(N):
                for c in range(3):
                    X[6 * j + c, inext] = X[6 * j + 3 + c, i] / inext
                    X[6 * j + 3 + c, inext] = acc[j, c] / inext

    def newtonian_buffers(N, MO):
        """Work arrays of ``_fast_newtonian_core``: ``(S, D, R2, R3INV, pair_i, pair_j)``, up to order MO."""
        pair_i, pair_j = np.triu_indices(N, 1)
        P = len(pair_i)
        return (np.zeros((MO + 1, 6, N)), np.zeros((MO + 1, 3, P)), np.zeros((MO + 1, P)), np.zeros((MO + 1, P)),
                pair_i.astype(np.int64), pair_j.astype(np.int64))

    _cache = {}
    _scalar_cache = {}

    def run_fast_newtonian(t, v, p, XVAR, ORDER, MO, use_numba=None):
        """
        Full setup/call/extract cycle for the Numba Newtonian cores --
        callable directly as a TIDES ``mincseries_func``. Maintains its own
        static buffers (keyed by shape), independent of
        ``exotides.nbody._nbody_mincseries_core``'s buffer (which reserves
        extra slots for the PN path this module doesn't need).

        ``use_numba``: ``"scalar"`` or ``"vectorized"`` picks the core;
        anything else leaves the choice to the number of pairs.
        """
        VAR = len(v)
        N = VAR // 6
        gm = float(p[0]) * np.asarray(p[1:1 + N], dtype=np.float64)
        XVAR[:ORDER + 1, 0] = 0.0
        XVAR[0, 0] = t
        XVAR[1, 0] = 1.0

        if not _use_vectorized(use_numba, N * (N - 1) // 2, MIN_PAIRS_VECTORIZED):
            buffers = _scalar_cache.get((N, MO))
            if buffers is None:
                pair_i, pair_j = np.triu_indices(N, 1)
                buffers = _scalar_cache[N, MO] = (np.zeros((VAR + 5 * len(pair_i), MO + 1)),
                                                  pair_i.astype(np.int64), pair_j.astype(np.int64))
            X, pair_i, pair_j = buffers
            X[:VAR, 0] = v
            _fast_newtonian_core_scalar(X, ORDER, gm, pair_i, pair_j)
            XVAR[:ORDER + 1, 1:VAR + 1] = X[:VAR, :ORDER + 1].T
            return

        buffers = _cache.get((N, MO))
        if buffers is None:
            buffers = _cache[N, MO] = newtonian_buffers(N, MO)
        S, D, R2, R3INV, pair_i, pair_j = buffers

        S[0] = np.asarray(v, dtype=np.float64).reshape(N, 6).T
        _fast_newtonian_core(S, D, R2, R3INV, ORDER, gm, pair_i, pair_j)
        XVAR[:ORDER + 1, 1:VAR + 1] = S[:ORDER + 1].transpose(0, 2, 1).reshape(ORDER + 1, VAR)

    # ------------------------------------------------------------------
    # Newtonian N-body in linearly transformed coordinates (Jacobi)
    # ------------------------------------------------------------------

    @njit(cache=True)
    def _fast_linear_core(X, ORDER, N, pair_i, pair_j, D, C, kin_rows):
        """
        Newtonian Taylor coefficients for a state made of N vectors w_k
        (rows 6k..6k+2 positions, 6k+3..6k+5 velocities of ``X``, which
        holds one series per row), linked to the bodies by
        d_pair = sum_k D[pair, k] w_k (pair separations) and
        dv_k/dt = sum_pair C[k, pair] d_pair / r_pair^3 (accelerations).
        Rows from 6N on are the auxiliary series, five per pair.
        """
        P = pair_i.shape[0]
        acc = np.empty((N, 3))
        q = np.empty(3)
        for i in range(ORDER):
            acc[:, :] = 0.0
            for pr in range(P):
                base = 6 * N + 5 * pr
                for c in range(3):
                    s = 0.0
                    for k in range(N):
                        dk = D[pr, k]
                        if dk != 0.0:
                            s += dk * X[6 * k + c, i]
                    X[base + c, i] = s
                X[base + 3, i] = (_mul_mc(X[base], X[base], i) + _mul_mc(X[base + 1], X[base + 1], i)
                                  + _mul_mc(X[base + 2], X[base + 2], i))
                X[base + 4, i] = _pow_mc_c(X[base + 3], -1.5, X[base + 4], i)
                for c in range(3):
                    q[c] = _mul_mc(X[base + c], X[base + 4], i)
                for k in range(N):
                    ck = C[k, pr]
                    if ck != 0.0:
                        for c in range(3):
                            acc[k, c] += ck * q[c]
            inext = i + 1
            for k in range(N):
                for c in range(3):
                    X[6 * k + c, inext] = X[6 * k + 3 + c, i] / inext
                    X[6 * k + 3 + c, inext] = acc[k, c] / inext
            # Vectors with no dynamics of their own (the barycentre) keep
            # a constant velocity whatever C says.
            for r in kin_rows:
                for c in range(3):
                    X[6 * r + 3 + c, inext] = 0.0

    @njit(cache=True, error_model="numpy")
    def _fast_linear_core_vectorized(S, D, R2, R3INV, ORDER, to_pairs, to_vectors, kin_rows):
        """
        The coefficients of ``_fast_linear_core``, bit by bit, with the pairs
        in the innermost loops as in ``_fast_newtonian_core``: faster from
        ``MIN_PAIRS_VECTORIZED_LINEAR`` pairs on. ``S`` (with the vectors w_k
        in the place of the bodies), ``D``, ``R2`` and ``R3INV`` are the arrays of
        ``_fast_newtonian_core``; ``to_pairs`` and ``to_vectors`` are the
        matrices D and C of ``_fast_linear_core``.
        """
        P, N = to_pairs.shape
        # Transposed copies, contiguous along the innermost loops.
        from_vector = np.empty((N, P))
        from_pair = np.empty((P, N))
        for k in range(N):
            for pr in range(P):
                from_vector[k, pr] = to_pairs[pr, k]
                from_pair[pr, k] = to_vectors[k, pr]
        q = np.empty((3, P))
        w = np.empty(P)
        for i in range(ORDER):
            # 1. Auxiliary series of the pairs and the order-i coefficient of
            #    d * r^-3. Zero matrix entries are skipped, here and below, so
            #    that a collision (r = 0) only affects the vectors it involves.
            for c in range(3):
                d = D[i, c]
                d[:] = 0.0
                for k in range(N):
                    coef = from_vector[k]
                    x = S[i, c, k]
                    for pr in range(P):
                        d[pr] += coef[pr] * x if coef[pr] != 0.0 else 0.0

            r2 = R2[i]
            r2[:] = 0.0
            for c in range(3):
                u = D[0, c]
                v = D[i, c]
                for pr in range(P):
                    w[pr] = u[pr] * v[pr]
                for j in range(1, i + 1):
                    u = D[j, c]
                    v = D[i - j, c]
                    for pr in range(P):
                        w[pr] += u[pr] * v[pr]
                for pr in range(P):
                    r2[pr] += w[pr]

            r3inv = R3INV[i]
            r2_0 = R2[0]
            if i == 0:
                for pr in range(P):
                    r3inv[pr] = r2_0[pr] ** -1.5
            else:
                u = R3INV[0]
                v = R2[i]
                factor = -1.5 * i
                for pr in range(P):
                    w[pr] = factor * u[pr] * v[pr]
                for j in range(1, i):
                    u = R3INV[j]
                    v = R2[i - j]
                    factor = -1.5 * (i - j) - j
                    for pr in range(P):
                        w[pr] += factor * u[pr] * v[pr]
                for pr in range(P):
                    r3inv[pr] = w[pr] / (i * r2_0[pr]) if r2_0[pr] != 0.0 else 0.0

            for c in range(3):
                qc = q[c]
                u = D[0, c]
                v = R3INV[i]
                for pr in range(P):
                    qc[pr] = u[pr] * v[pr]
                for j in range(1, i + 1):
                    u = D[j, c]
                    v = R3INV[i - j]
                    for pr in range(P):
                        qc[pr] += u[pr] * v[pr]

            # 2. Next-order state: each vector receives the terms of the pairs
            #    in increasing order.
            inext = i + 1
            for c in range(3):
                acc = S[inext, 3 + c]
                acc[:] = 0.0
                for pr in range(P):
                    coef = from_pair[pr]
                    x = q[c, pr]
                    for k in range(N):
                        acc[k] += coef[k] * x if coef[k] != 0.0 else 0.0
                for k in range(N):
                    S[inext, c, k] = S[i, 3 + c, k] / inext
                    acc[k] /= inext
                for r in kin_rows:
                    acc[r] = 0.0

    _linear_cache = {}
    _linear_vectorized_cache = {}

    def run_fast_linear(t, v, XVAR, ORDER, MO, pair_i, pair_j, D, C, kin_rows, use_numba=None):
        """
        TIDES ``mincseries`` cycle for ``_fast_linear_core`` (see there and
        exotides/jacobi.py, which builds ``D`` and ``C``). ``kin_rows`` lists
        the vectors whose velocity is constant (int64 array).
        ``use_numba`` as in ``run_fast_newtonian``.
        """
        nvar = len(v)
        N = nvar // 6
        P = pair_i.shape[0]
        XVAR[:ORDER + 1, 0] = 0.0
        XVAR[0, 0] = t
        XVAR[1, 0] = 1.0

        if _use_vectorized(use_numba, P, MIN_PAIRS_VECTORIZED_LINEAR):
            buffers = _linear_vectorized_cache.get((N, MO))
            if buffers is None:
                buffers = _linear_vectorized_cache[N, MO] = newtonian_buffers(N, MO)[:4]
            S = buffers[0]
            S[0] = np.asarray(v, dtype=np.float64).reshape(N, 6).T
            _fast_linear_core_vectorized(*buffers, ORDER, D, C, kin_rows)
            XVAR[:ORDER + 1, 1:nvar + 1] = S[:ORDER + 1].transpose(0, 2, 1).reshape(ORDER + 1, nvar)
            return

        rows = 6 * N + 5 * P
        key = (rows, MO)
        X = _linear_cache.get(key)
        if X is None:
            X = np.empty((rows, MO + 1))
            _linear_cache[key] = X
        X.fill(0.0)
        X[:nvar, 0] = v
        _fast_linear_core(X, ORDER, N, pair_i, pair_j, D, C, kin_rows)
        XVAR[:ORDER + 1, 1:nvar + 1] = X[:nvar, :ORDER + 1].T
