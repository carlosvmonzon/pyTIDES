"""
tests/helpers/reference_problems.py

Hand-written Taylor-series generators of two reference problems, translated
from the examples of the original C TIDES (``minc_kepler.c``,
``minc_lorenz.c``). test_kepler.py and test_lorenz.py integrate them against
the C reference solutions, and test_generic.py uses them as an independent
reference for the generated generators of exotides/generic/mincseries.py.

They show what a series generator looks like inside, but they are not the
way to set up a new problem: for that, write the right-hand side as an
ordinary Python function and pass it to ``exotides.generic.make_mincseries``
(README, Features Guide section 8).
"""

import numpy as np

from exotides.core import HAS_GMPY2, gmpy2, mul_mc, pow_mc_c


def kepler_mincseries(t, v, p, XVAR, ORDER, MO):
    # Series generator equivalent to the C example std_kepler/minc_kepler:
    # x' = vx, y' = vy, vx' = -mu*x/r^3, vy' = -mu*y/r^3.
    x, y, vx, vy = range(1, 5)
    is_mpfr = HAS_GMPY2 and any(isinstance(value, gmpy2.mpfr) for value in v)
    dtype = object if is_mpfr else np.float64
    zero = gmpy2.mpfr("0.0") if is_mpfr else 0.0
    one = gmpy2.mpfr("1.0") if is_mpfr else 1.0
    r2 = np.empty(MO + 1, dtype=dtype)
    r3inv = np.empty(MO + 1, dtype=dtype)
    r2.fill(zero)
    r3inv.fill(zero)

    XVAR[: ORDER + 1, :] = zero
    XVAR[0, 0] = t
    XVAR[1, 0] = one
    XVAR[0, x] = v[0]
    XVAR[0, y] = v[1]
    XVAR[0, vx] = v[2]
    XVAR[0, vy] = v[3]

    for i in range(ORDER):
        # At each order, update r^-3 and write the next Taylor coefficient
        # of position and velocity.
        r2[i] = mul_mc(XVAR[:, x], XVAR[:, x], i) + mul_mc(XVAR[:, y], XVAR[:, y], i)
        r3inv[i] = pow_mc_c(r2, -1.5, r3inv, i)

        inext = i + 1
        XVAR[inext, x] = XVAR[i, vx] / inext
        XVAR[inext, y] = XVAR[i, vy] / inext
        XVAR[inext, vx] = -p[0] * mul_mc(XVAR[:, x], r3inv, i) / inext
        XVAR[inext, vy] = -p[0] * mul_mc(XVAR[:, y], r3inv, i) / inext


def lorenz_mincseries(t, v, p, XVAR, ORDER, MO):
    # Series generator equivalent to the C example std_lorenz/minc_lorenz:
    # the chaotic Lorenz system with parameters sigma, rho and beta.
    x, y, z = range(1, 4)
    sigma, rho, beta = p
    is_mpfr = HAS_GMPY2 and any(isinstance(value, gmpy2.mpfr) for value in v)
    zero = gmpy2.mpfr("0.0") if is_mpfr else 0.0
    one = gmpy2.mpfr("1.0") if is_mpfr else 1.0

    XVAR[: ORDER + 1, :] = zero
    XVAR[0, 0] = t
    XVAR[1, 0] = one
    XVAR[0, x] = v[0]
    XVAR[0, y] = v[1]
    XVAR[0, z] = v[2]

    for i in range(ORDER):
        # The products xy and xz are computed as products of series, not as
        # products of scalar state values.
        xy = mul_mc(XVAR[:, x], XVAR[:, y], i)
        xz = mul_mc(XVAR[:, x], XVAR[:, z], i)

        inext = i + 1
        XVAR[inext, x] = sigma * (XVAR[i, y] - XVAR[i, x]) / inext
        XVAR[inext, y] = (rho * XVAR[i, x] - XVAR[i, y] - xz) / inext
        XVAR[inext, z] = (xy - beta * XVAR[i, z]) / inext
