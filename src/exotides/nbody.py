"""
exotides/nbody.py

N-body dynamics for the TIDES integrator.

Contents
--------
- nbody_mincseries     - TIDES-compatible Taylor-series generator for the
                         gravitational N-body equations of motion.
- nbody_pn_mincseries  - the same, plus the pairwise 1PN correction
                         (exotides/relativity.py).
- pack_state           - flatten (positions, velocities) → 1-D state vector.
- unpack_state         - split 1-D state vector → (positions, velocities).
- compute_energy       - total mechanical energy (T + V) for N-body systems.

Oblate bodies (J2, J3, ...) are handled by exotides/zonal.py, which builds its own
generator with exotides.generic.make_mincseries.

``pack_state`` builds plain float64 unless it is given gmpy2.mpfr values, in
which case it keeps them. The integration precision itself is chosen by
exotides.core.TidesSolver's ``is_mpfr`` (auto-detected from the state by
default; ``True`` converts v_init/p_init via exotides.core.to_mpfr
regardless of the dtype they were built in).

See also exotides.core for as_float64/vector_norm, the mpfr-aware array
helpers used throughout this module's callers (plotting, tests).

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
from .core import mul_mc, pow_mc_c, HAS_GMPY2, gmpy2, keep_mpfr, state_context, vector_norm
from .relativity import has_pn_params, pn_speed_of_light
from . import _fast_nbody

# Tracks which (N, is_mpfr, use_numba) combinations _report_nbody_setup has
# already printed -- nbody_mincseries/nbody_pn_mincseries are invoked once
# per Taylor order per step, so printing on every call would flood stdout.
_reported_nbody_setups = set()


def _report_nbody_setup(n_bodies, is_mpfr, use_numba):
    """Print the N-body problem setup once per distinct combination."""
    settings = (n_bodies, is_mpfr, use_numba)
    if settings in _reported_nbody_setups:
        return
    _reported_nbody_setups.add(settings)
    precision = "mpfr (arbitrary precision)" if is_mpfr else "float64 (double precision)"
    backend = "numba" if use_numba else "pure Python"
    print(f"N-body problem: {n_bodies} added bodies, precision={precision}, backend={backend}")


# Per-pair auxiliary Taylor series slots: dx,dy,dz,r2,r3inv (Newtonian,
# always used) plus dvx,dvy,dvz,rinv,rv_dot,D,E,C (1PN-only, see
# _nbody_mincseries_core's PN block and exotides/relativity.py). Always
# reserved regardless of include_pn so the shared static buffer never needs
# resizing when switching between Newtonian/PN calls in the same process.
_PAIR_SLOTS = 13


# ---------------------------------------------------------------------------
# TIDES N-body series generator
# ---------------------------------------------------------------------------

def _nbody_mincseries_core(t, v, p, XVAR, ORDER, MO, include_pn=False):
    """
    TIDES-compatible Taylor-series generator for the N-body problem.

    Supports both standard ``float64`` arrays and object arrays of
    ``gmpy2.mpfr`` for arbitrary multiple precision.

    State layout (per body j, 0-indexed):
        v[6j+0] = x_j,  v[6j+1] = y_j,  v[6j+2] = z_j
        v[6j+3] = vx_j, v[6j+4] = vy_j, v[6j+5] = vz_j

    Parameters
    ----------
    t : scalar
        Current time.
    v : array-like, length 6*N
        Current state.
    p : array-like, length 1+N (+1 if include_pn)
        Parameters: p[0]=G, p[1..N]=masses, plus a trailing speed of light
        (exotides/relativity.py) if include_pn.
    XVAR : ndarray, shape (MO+1, nvar+1)
        Output array filled with Taylor coefficients.
    ORDER : int
        Number of Taylor orders to compute.
    MO : int
        Maximum order (pre-allocated buffer size hint).
    include_pn : bool
        If True, add the pairwise "dominant mass" 1PN correction (see
        exotides/relativity.py) to the lighter body of each pair.
    """
    VAR = len(v)
    N   = VAR // 6
    P   = N * (N - 1) // 2
    TT  = VAR + _PAIR_SLOTS * P

    stride = MO + 1

    is_mpfr = HAS_GMPY2 and isinstance(v[0], gmpy2.mpfr)
    dtype   = object if is_mpfr else np.float64

    # Static buffer, reused across calls to avoid allocating memory at every
    # integrator step. It only grows when the required size changes.
    cache = _nbody_mincseries_core
    if (
        not hasattr(cache, "_XX_flat")
        or cache._XX_flat is None
        or TT > cache._alloc_TT
        or MO > cache._alloc_MO
        or not hasattr(cache, "_alloc_dtype")
        or cache._alloc_dtype is not dtype
    ):
        cache._XX_flat = np.empty((TT + 1) * stride, dtype=dtype)
        cache._alloc_TT = TT
        cache._alloc_MO = MO
        cache._alloc_dtype = dtype

    XX_flat = cache._XX_flat
    if is_mpfr:
        XX_flat.fill(gmpy2.mpfr("0.0"))
    else:
        XX_flat.fill(0.0)

    # Time series: t(tau) = t0 + tau, so its order-1 coefficient is 1.
    XX_flat[0] = t
    XX_flat[1] = gmpy2.mpfr("1.0") if is_mpfr else 1.0   # d(t)/dt = 1

    # Order 0: current positions and velocities.
    for idx in range(1, VAR + 1):
        XX_flat[idx * stride] = v[idx - 1]

    G = p[0]
    zero = gmpy2.mpfr("0.0") if is_mpfr else 0.0
    gm = [G * p[1 + j] for j in range(N)]

    if include_pn:
        if not has_pn_params(p, N):
            raise ValueError(
                "include_pn=True requires p to carry the trailing speed-of-light "
                "parameter -- see exotides.relativity.append_pn_params"
            )
        pn_c = pn_speed_of_light(p, N)

    for i in range(ORDER):
        # Order-i coefficients of the accelerations, accumulated pair by
        # pair: every pair term is computed once and added to both bodies
        # with opposite signs.
        acc_x = [zero] * N
        acc_y = [zero] * N
        acc_z = [zero] * N

        # ------------------------------------------------------------------
        # 1. For every pair, build dx, dy, dz, r^2 and r^-3 (auxiliary series
        #    reused at the following orders) and add the pair's terms to the
        #    accelerations of both bodies.
        # ------------------------------------------------------------------
        for j in range(N):
            for k in range(j + 1, N):
                pair_idx = j * (2 * N - 1 - j) // 2 + k - j - 1
                base = VAR + _PAIR_SLOTS * pair_idx

                dx_row   = base + 1
                dy_row   = base + 2
                dz_row   = base + 3
                r2_row   = base + 4
                r3inv_row = base + 5

                u_dx    = XX_flat[dx_row    * stride : (dx_row    + 1) * stride]
                u_dy    = XX_flat[dy_row    * stride : (dy_row    + 1) * stride]
                u_dz    = XX_flat[dz_row    * stride : (dz_row    + 1) * stride]
                u_r2    = XX_flat[r2_row    * stride : (r2_row    + 1) * stride]
                u_r3inv = XX_flat[r3inv_row * stride : (r3inv_row + 1) * stride]

                u_xj = XX_flat[(6 * j + 1) * stride : (6 * j + 2) * stride]
                u_xk = XX_flat[(6 * k + 1) * stride : (6 * k + 2) * stride]
                u_yj = XX_flat[(6 * j + 2) * stride : (6 * j + 3) * stride]
                u_yk = XX_flat[(6 * k + 2) * stride : (6 * k + 3) * stride]
                u_zj = XX_flat[(6 * j + 3) * stride : (6 * j + 4) * stride]
                u_zk = XX_flat[(6 * k + 3) * stride : (6 * k + 4) * stride]

                u_dx[i] = u_xk[i] - u_xj[i]
                u_dy[i] = u_yk[i] - u_yj[i]
                u_dz[i] = u_zk[i] - u_zj[i]

                u_r2[i] = (
                    mul_mc(u_dx, u_dx, i)
                    + mul_mc(u_dy, u_dy, i)
                    + mul_mc(u_dz, u_dz, i)
                )

                u_r3inv[i] = pow_mc_c(u_r2, -1.5, u_r3inv, i)

                # Newtonian terms: a_j += G m_k d r^-3, a_k -= G m_j d r^-3,
                # with d = r_k - r_j. Each body still receives its terms in
                # increasing order of the other body's index.
                qx = mul_mc(u_dx, u_r3inv, i)
                qy = mul_mc(u_dy, u_r3inv, i)
                qz = mul_mc(u_dz, u_r3inv, i)
                acc_x[j] += gm[k] * qx
                acc_y[j] += gm[k] * qy
                acc_z[j] += gm[k] * qz
                acc_x[k] -= gm[j] * qx
                acc_y[k] -= gm[j] * qy
                acc_z[k] -= gm[j] * qz

                if include_pn:
                    # 1PN auxiliary series (see exotides/relativity.py for the
                    # derivation): relative velocity, r^-1, v.r_vec (rv_dot),
                    # D = 4*GM_heavy/r - v^2, E = D*r^-3, C = rv_dot*r^-3.
                    # v^2 itself doesn't need its own persistent slot -- it's
                    # only ever used (as a scalar) to build D at this same
                    # order, never as an array input to a later convolution.
                    u_dvx  = XX_flat[(base +  6) * stride : (base +  7) * stride]
                    u_dvy  = XX_flat[(base +  7) * stride : (base +  8) * stride]
                    u_dvz  = XX_flat[(base +  8) * stride : (base +  9) * stride]
                    u_rinv = XX_flat[(base +  9) * stride : (base + 10) * stride]
                    u_rvd  = XX_flat[(base + 10) * stride : (base + 11) * stride]
                    u_d    = XX_flat[(base + 11) * stride : (base + 12) * stride]
                    u_e    = XX_flat[(base + 12) * stride : (base + 13) * stride]
                    u_c    = XX_flat[(base + 13) * stride : (base + 14) * stride]

                    u_vxj = XX_flat[(6 * j + 4) * stride : (6 * j + 5) * stride]
                    u_vxk = XX_flat[(6 * k + 4) * stride : (6 * k + 5) * stride]
                    u_vyj = XX_flat[(6 * j + 5) * stride : (6 * j + 6) * stride]
                    u_vyk = XX_flat[(6 * k + 5) * stride : (6 * k + 6) * stride]
                    u_vzj = XX_flat[(6 * j + 6) * stride : (6 * j + 7) * stride]
                    u_vzk = XX_flat[(6 * k + 6) * stride : (6 * k + 7) * stride]

                    u_dvx[i] = u_vxk[i] - u_vxj[i]
                    u_dvy[i] = u_vyk[i] - u_vyj[i]
                    u_dvz[i] = u_vzk[i] - u_vzj[i]

                    u_rinv[i] = pow_mc_c(u_r2, -0.5, u_rinv, i)

                    vv_i = (
                        mul_mc(u_dvx, u_dvx, i)
                        + mul_mc(u_dvy, u_dvy, i)
                        + mul_mc(u_dvz, u_dvz, i)
                    )
                    u_rvd[i] = (
                        mul_mc(u_dvx, u_dx, i)
                        + mul_mc(u_dvy, u_dy, i)
                        + mul_mc(u_dvz, u_dz, i)
                    )

                    gm_heavy = G * (p[1 + j] if p[1 + j] >= p[1 + k] else p[1 + k])
                    u_d[i] = 4.0 * gm_heavy * u_rinv[i] - vv_i

                    u_e[i] = mul_mc(u_d, u_r3inv, i)
                    u_c[i] = mul_mc(u_rvd, u_r3inv, i)

                    # Only the lighter body of the pair gets the correction
                    # (the "dominant mass" approximation -- see
                    # exotides/relativity.py). Tied masses get it both ways,
                    # which degrades gracefully into a symmetric-ish
                    # approximation rather than an arbitrary one-sided pick.
                    # With r and v of the light body relative to the heavy
                    # one (= -d and -dv for body j, +d and +dv for body k):
                    # a_PN = -/+ (GM/c^2) (E d + 4 C dv).
                    bx = mul_mc(u_e, u_dx, i) + 4.0 * mul_mc(u_c, u_dvx, i)
                    by = mul_mc(u_e, u_dy, i) + 4.0 * mul_mc(u_c, u_dvy, i)
                    bz = mul_mc(u_e, u_dz, i) + 4.0 * mul_mc(u_c, u_dvz, i)
                    pn_scale = gm_heavy / (pn_c * pn_c)
                    if p[1 + j] <= p[1 + k]:
                        acc_x[j] -= pn_scale * bx
                        acc_y[j] -= pn_scale * by
                        acc_z[j] -= pn_scale * bz
                    if p[1 + k] <= p[1 + j]:
                        acc_x[k] += pn_scale * bx
                        acc_y[k] += pn_scale * by
                        acc_z[k] += pn_scale * bz

        # ------------------------------------------------------------------
        # 2. Write the next Taylor coefficient of every state variable.
        # ------------------------------------------------------------------
        inext = i + 1
        for j in range(N):
            # Kinematic derivatives: dx/dt = vx, dy/dt = vy, dz/dt = vz.
            XX_flat[(6 * j + 1) * stride + inext] = XX_flat[(6 * j + 4) * stride + i] / inext
            XX_flat[(6 * j + 2) * stride + inext] = XX_flat[(6 * j + 5) * stride + i] / inext
            XX_flat[(6 * j + 3) * stride + inext] = XX_flat[(6 * j + 6) * stride + i] / inext

            # Dynamical derivatives: dv/dt = gravitational acceleration.
            XX_flat[(6 * j + 4) * stride + inext] = acc_x[j] / inext
            XX_flat[(6 * j + 5) * stride + inext] = acc_y[j] / inext
            XX_flat[(6 * j + 6) * stride + inext] = acc_z[j] / inext

    # Copy only time and the state variables into the layout TidesSolver
    # expects; the auxiliary series remain an internal detail.
    for j in range(VAR + 1):
        XVAR[:ORDER + 1, j] = XX_flat[j * stride : j * stride + ORDER + 1]


def nbody_mincseries(t, v, p, XVAR, ORDER, MO, use_numba=None):
    """
    TIDES-compatible Taylor-series generator for the gravitational N-body
    problem.

    This keeps the original point-mass Newtonian dynamics. Use
    ``nbody_pn_mincseries`` when the parameter vector includes a 1PN
    correction.

    ``use_numba`` explicitly selects the float64 Numba-JIT core
    (``exotides/_fast_nbody.py``) instead of the pure-Python one --
    numerically identical either way, just faster when available:

    - ``None`` (default): use it when available and the state isn't
      arbitrary-precision (``gmpy2.mpfr``).
    - ``True``: force it. Raises ``ValueError`` if Numba isn't installed, or
      if ``v`` is already ``gmpy2.mpfr`` -- Numba's JIT only compiles
      fixed-width native types, not arbitrary-precision Python objects, so
      that combination is never possible, not just undesirable. This
      function only sees the state vector it was handed, so it can't
      silently downgrade it to float64 -- callers that want "Numba wins,
      just use double precision" should decide that before building ``v``
      (``HierarchicalSystemTemplates.solve_nbody``, for instance, always
      integrates in double precision).
    - ``"scalar"`` or ``"vectorized"``: like ``True``, and pick which of the
      two Numba cores runs: one pair after another, or several pairs at once.
      The coefficients are the same bit by bit; ``None`` and ``True`` take
      the faster one for the number of bodies (scalar with 2 or 3).
    - ``False``: force the pure-Python core even when Numba is available
      (e.g. to benchmark against it, or work around a JIT issue).
    """
    is_mpfr = HAS_GMPY2 and isinstance(v[0], gmpy2.mpfr)
    _fast_nbody.check_core(use_numba)
    if use_numba is None:
        use_numba = not is_mpfr and _fast_nbody.HAS_NUMBA
    elif use_numba:
        if is_mpfr:
            raise ValueError(
                f"use_numba={use_numba!r} is incompatible with arbitrary-precision "
                "(gmpy2.mpfr) state -- Numba cannot JIT-compile mpfr objects"
            )
        if not _fast_nbody.HAS_NUMBA:
            raise ValueError(f"use_numba={use_numba!r} requested but numba is not installed")

    _report_nbody_setup(len(v) // 6, is_mpfr, bool(use_numba))

    if use_numba:
        return _fast_nbody.run_fast_newtonian(t, v, p, XVAR, ORDER, MO, use_numba)
    return _nbody_mincseries_core(t, v, p, XVAR, ORDER, MO)


def nbody_pn_mincseries(t, v, p, XVAR, ORDER, MO):
    """
    TIDES-compatible Taylor-series generator for N-body dynamics with the
    pairwise "dominant mass" 1PN relativistic correction (see
    exotides/relativity.py).

    Parameter layout:
        p = [G, m0, ..., mN-1, c]
    """
    is_mpfr = HAS_GMPY2 and isinstance(v[0], gmpy2.mpfr)
    _report_nbody_setup(len(v) // 6, is_mpfr, False)
    return _nbody_mincseries_core(t, v, p, XVAR, ORDER, MO, include_pn=True)


def _traced_equivalent(relativity, n_extra):
    def generator_for(p):
        from .forces import make_nbody_mincseries
        return make_nbody_mincseries(len(p) - 1 - n_extra, relativity=relativity)
    return generator_for


# The same equations as traced generators, for TidesSolver(precision="dd").
nbody_mincseries.generator_for = _traced_equivalent(None, 0)
nbody_pn_mincseries.generator_for = _traced_equivalent("pn", 1)


# ---------------------------------------------------------------------------
# State packing / unpacking helpers
# ---------------------------------------------------------------------------

def pack_state(positions, velocities):
    """
    Flatten (positions, velocities) arrays into a single state vector.

    Parameters
    ----------
    positions : array-like, shape (N, 3)
    velocities : array-like, shape (N, 3)

    Returns
    -------
    ndarray, shape (6*N,)
        Interleaved as [x0,y0,z0,vx0,vy0,vz0, x1,y1,z1, ...].
    """
    positions  = np.asarray(positions)
    velocities = np.asarray(velocities)
    N = len(positions)

    is_mpfr = HAS_GMPY2 and (
        any(isinstance(x, gmpy2.mpfr) for x in positions.flat)
        or any(isinstance(x, gmpy2.mpfr) for x in velocities.flat)
    )
    dtype = object if is_mpfr else np.float64

    # Interleave positions and velocities body by body, matching the layout
    # of the C TIDES code.
    flat = np.empty(6 * N, dtype=dtype)
    for i in range(N):
        flat[6 * i     : 6 * i + 3] = positions[i]
        flat[6 * i + 3 : 6 * i + 6] = velocities[i]
    return flat


def unpack_state(flat_state):
    """
    Split a flat state vector into position and velocity arrays.

    Parameters
    ----------
    flat_state : array-like
        Either shape (6*N,) for a single snapshot or (steps, 6*N) for a
        trajectory.

    Returns
    -------
    positions : ndarray
        Shape (N, 3) or (steps, N, 3).
    velocities : ndarray
        Shape (N, 3) or (steps, N, 3).
    """
    flat_state = np.asarray(flat_state)
    is_mpfr    = HAS_GMPY2 and any(isinstance(x, gmpy2.mpfr) for x in flat_state.flat)
    dtype      = object if is_mpfr else np.float64

    # Accepts either a single state or a whole trajectory.
    if flat_state.ndim == 1:
        N          = len(flat_state) // 6
        positions  = np.empty((N, 3), dtype=dtype)
        velocities = np.empty((N, 3), dtype=dtype)
        for i in range(N):
            positions[i]  = flat_state[6 * i     : 6 * i + 3]
            velocities[i] = flat_state[6 * i + 3 : 6 * i + 6]
        return positions, velocities

    steps, VAR = flat_state.shape
    N          = VAR // 6
    positions  = np.empty((steps, N, 3), dtype=dtype)
    velocities = np.empty((steps, N, 3), dtype=dtype)
    for i in range(N):
        positions[:, i, :]  = flat_state[:, 6 * i     : 6 * i + 3]
        velocities[:, i, :] = flat_state[:, 6 * i + 3 : 6 * i + 6]
    return positions, velocities


# ---------------------------------------------------------------------------
# Energy computation
# ---------------------------------------------------------------------------

def compute_energy(state, masses, G):
    """
    Total mechanical energy E = T + V of an N-body system.

    Parameters
    ----------
    state : ndarray
        Shape (6*N,) for a single snapshot or (steps, 6*N) for a trajectory.
    masses : array-like, length N
        Masses of the bodies.
    G : scalar
        Gravitational constant.

    Returns
    -------
    ndarray of length *steps* (or a scalar for a single snapshot).

    An ``mpfr`` state is computed at its own precision, whatever the current
    gmpy2 context, with float masses and G read as the decimals they print
    as (as in the integration).
    """
    state = np.asarray(state)
    if HAS_GMPY2 and isinstance(state.flat[0], gmpy2.mpfr):
        with state_context(state):
            return _compute_energy(state, [keep_mpfr(m) for m in masses], keep_mpfr(G))
    return _compute_energy(state, masses, G)


def _compute_energy(state, masses, G):
    # Normalize to trajectory form so that both cases share one computation.
    is_trajectory = state.ndim == 2
    if not is_trajectory:
        state = state[np.newaxis, :]

    steps, VAR = state.shape
    N          = VAR // 6

    is_mpfr = HAS_GMPY2 and isinstance(state[0, 0], gmpy2.mpfr)
    dtype   = object if is_mpfr else np.float64

    T = np.empty(steps, dtype=dtype)
    V = np.empty(steps, dtype=dtype)
    T.fill(gmpy2.mpfr("0.0") if is_mpfr else 0.0)
    V.fill(gmpy2.mpfr("0.0") if is_mpfr else 0.0)

    for i in range(N):
        # Kinetic energy of each body.
        vx = state[:, 6 * i + 3]
        vy = state[:, 6 * i + 4]
        vz = state[:, 6 * i + 5]
        T += 0.5 * masses[i] * (vx**2 + vy**2 + vz**2)

        # Gravitational potential energy of each pair, counted once.
        for j in range(i + 1, N):
            dx = state[:, 6 * j]     - state[:, 6 * i]
            dy = state[:, 6 * j + 1] - state[:, 6 * i + 1]
            dz = state[:, 6 * j + 2] - state[:, 6 * i + 2]

            r = vector_norm(np.stack([dx, dy, dz], axis=-1), axis=-1)
            V -= G * masses[i] * masses[j] / r

    energy = T + V
    return energy if is_trajectory else energy[0]
