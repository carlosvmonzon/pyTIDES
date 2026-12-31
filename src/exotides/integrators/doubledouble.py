"""
exotides/integrators/doubledouble.py

Double-double arithmetic for ``TidesSolver(..., precision="dd")``, compiled
with Numba: about 32 significant digits (106-bit significands) at a small
fraction of the cost of ``gmpy2.mpfr``.

A double-double number is an unevaluated sum hi + lo of two float64 values
with |lo| <= ulp(hi)/2. Sums and products are made exact with the
error-free transformations of Knuth (two_sum) and Dekker (two_prod, with
Veltkamp's splitting, so no fused multiply-add is needed), following the
algorithms of the QD library (Hida, Li & Bailey 2001). The exponent range
is that of float64; there are no NaN/inf guarantees in the low part.

This module only holds the arithmetic (``DoubleDoubleSeries``): the Taylor
coefficients of the state and the evaluation of the polynomial. The order,
the step, the output grid and the events are those of ``TidesSolver``, which
computes them from the high parts (the norms need no more digits) and keeps
the time in ``gmpy2.mpfr``.

The coefficients come from the operation list of a right-hand side traced by
exotides.generic.make_mincseries, replayed at every order as in
exotides/generic/_fast_tape.py: ``+ - * /`` and powers with integer or half-integer
exponents (square roots included), which is all that the equations of
exotides/forces.py use (point masses, 1PN, J2, Jacobi coordinates). ``exp``,
``log``, ``sin``, ``cos`` and other powers have no double-double version
here and are refused. The hand-written N-body generators are replaced by
their traced equivalent (their ``generator_for`` attribute).

Floats in the state, the parameters and the constants of the right-hand side
are read as the decimals they print as (0.1 is 1/10), as ``TidesSolver`` does
in ``mpfr``.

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

import functools
import math
from fractions import Fraction

import numpy as np

from ..generic._fast_tape import EncodedTape
from ..core import HAS_GMPY2, TidesSolver, dd_context, gmpy2, to_mpfr

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:  # pragma: no cover - depends on the installation
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f


_SPLITTER = 134217729.0  # 2**27 + 1


# ---------------------------------------------------------------------------
# Double-double primitives (QD library algorithms)
# ---------------------------------------------------------------------------

@njit(cache=True, inline="always")
def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


@njit(cache=True, inline="always")
def quick_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


@njit(cache=True, inline="always")
def _split(a):
    t = _SPLITTER * a
    hi = t - (t - a)
    return hi, a - hi


@njit(cache=True, inline="always")
def two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


@njit(cache=True, inline="always")
def dd_add(ah, al, bh, bl):
    s, e = two_sum(ah, bh)
    t, f = two_sum(al, bl)
    e += t
    s, e = quick_two_sum(s, e)
    e += f
    return quick_two_sum(s, e)


@njit(cache=True, inline="always")
def dd_mul(ah, al, bh, bl):
    p, e = two_prod(ah, bh)
    e += ah * bl + al * bh
    return quick_two_sum(p, e)


@njit(cache=True, inline="always")
def dd_mul_d(ah, al, b):
    p, e = two_prod(ah, b)
    e += al * b
    return quick_two_sum(p, e)


@njit(cache=True, inline="always")
def dd_div(ah, al, bh, bl):
    q1 = ah / bh
    ph, pl = dd_mul_d(bh, bl, q1)
    rh, rl = dd_add(ah, al, -ph, -pl)
    q2 = rh / bh
    ph, pl = dd_mul_d(bh, bl, q2)
    rh, rl = dd_add(rh, rl, -ph, -pl)
    q3 = rh / bh
    q1, q2 = quick_two_sum(q1, q2)
    return dd_add(q1, q2, q3, 0.0)


@njit(cache=True, inline="always")
def dd_div_d(ah, al, b):
    q1 = ah / b
    ph, pl = two_prod(q1, b)
    rh, rl = dd_add(ah, al, -ph, -pl)
    q2 = rh / b
    ph, pl = two_prod(q2, b)
    rh, rl = dd_add(rh, rl, -ph, -pl)
    q3 = rh / b
    q1, q2 = quick_two_sum(q1, q2)
    return dd_add(q1, q2, q3, 0.0)


@njit(cache=True, inline="always")
def dd_sqrt(ah, al):
    if ah <= 0.0:
        return (0.0, 0.0) if ah == 0.0 else (np.nan, np.nan)
    x = 1.0 / math.sqrt(ah)
    ax = ah * x
    sh, sl = two_prod(ax, ax)
    dh, dl = dd_add(ah, al, -sh, -sl)
    return two_sum(ax, dh * (x * 0.5))


# ---------------------------------------------------------------------------
# Taylor coefficients of a traced right-hand side
# ---------------------------------------------------------------------------

@njit(cache=True)
def dd_half_power(ah, al, twice):
    """(ah + al) ** (twice / 2) for an integer ``twice``."""
    rh, rl = 1.0, 0.0
    for _ in range(abs(twice) // 2):
        rh, rl = dd_mul(rh, rl, ah, al)
    if twice % 2 != 0:
        sh, sl = dd_sqrt(ah, al)
        rh, rl = dd_mul(rh, rl, sh, sl)
    if twice < 0:
        rh, rl = dd_div(1.0, 0.0, rh, rl)
    return rh, rl


@njit(cache=True)
def _tape_constants(Zh, Zl, tape, ph, pl):
    """Order-0 coefficients of the constant nodes; their other orders stay zero."""
    opcode, arg0, arg1, twice, index, is_const, const_nodes, series_nodes, var_row, time_row, outputs, ch, cl = tape
    for i in const_nodes:
        op = opcode[i]
        a = arg0[i]
        b = arg1[i]
        if op == 3:              # opcodes of exotides/generic/_fast_tape.py
            Zh[i, 0], Zl[i, 0] = ch[i], cl[i]
        elif op == 2:
            Zh[i, 0], Zl[i, 0] = ph[index[i]], pl[index[i]]
        elif op == 4:
            Zh[i, 0], Zl[i, 0] = dd_add(Zh[a, 0], Zl[a, 0], Zh[b, 0], Zl[b, 0])
        elif op == 5:
            Zh[i, 0], Zl[i, 0] = dd_add(Zh[a, 0], Zl[a, 0], -Zh[b, 0], -Zl[b, 0])
        elif op == 6:
            Zh[i, 0], Zl[i, 0] = dd_mul(Zh[a, 0], Zl[a, 0], Zh[b, 0], Zl[b, 0])
        elif op == 7:
            Zh[i, 0], Zl[i, 0] = dd_div(Zh[a, 0], Zl[a, 0], Zh[b, 0], Zl[b, 0])
        elif op == 8:
            Zh[i, 0], Zl[i, 0] = -Zh[a, 0], -Zl[a, 0]
        else:
            Zh[i, 0], Zl[i, 0] = dd_half_power(Zh[a, 0], Zl[a, 0], twice[i])


@njit(cache=True)
def _tape_coefficients(Xh, Xl, order, th, tl, Zh, Zl, tape):
    """
    Taylor coefficients 1..order of the state into ``Xh``, ``Xl`` (whose row
    0 holds the state), with the recurrences of exotides/generic/_fast_tape.py.
    ``Zh[i, k]`` is the order-k coefficient of node i.
    """
    opcode, arg0, arg1, twice, index, is_const, const_nodes, series_nodes, var_row, time_row, outputs, ch, cl = tape
    if time_row >= 0:
        Zh[time_row, 0], Zl[time_row, 0] = th, tl
        Zh[time_row, 1], Zl[time_row, 1] = 1.0, 0.0
    n_var = var_row.shape[0]
    for v in range(n_var):
        Zh[var_row[v], 0], Zl[var_row[v], 0] = Xh[0, v], Xl[0, v]
    for k in range(order):
        for i in series_nodes:
            op = opcode[i]
            a = arg0[i]
            b = arg1[i]
            if op == 4:
                sh, sl = dd_add(Zh[a, k], Zl[a, k], Zh[b, k], Zl[b, k])
            elif op == 5:
                sh, sl = dd_add(Zh[a, k], Zl[a, k], -Zh[b, k], -Zl[b, k])
            elif op == 6:
                if is_const[a]:
                    sh, sl = dd_mul(Zh[a, 0], Zl[a, 0], Zh[b, k], Zl[b, k])
                elif is_const[b]:
                    sh, sl = dd_mul(Zh[a, k], Zl[a, k], Zh[b, 0], Zl[b, 0])
                else:
                    sh, sl = 0.0, 0.0
                    for j in range(k + 1):
                        qh, ql = dd_mul(Zh[a, j], Zl[a, j], Zh[b, k - j], Zl[b, k - j])
                        sh, sl = dd_add(sh, sl, qh, ql)
            elif op == 7:
                sh, sl = Zh[a, k], Zl[a, k]
                if not is_const[b]:
                    for j in range(1, k + 1):
                        qh, ql = dd_mul(Zh[b, j], Zl[b, j], Zh[i, k - j], Zl[i, k - j])
                        sh, sl = dd_add(sh, sl, -qh, -ql)
                sh, sl = dd_div(sh, sl, Zh[b, 0], Zl[b, 0])
            elif op == 8:
                sh, sl = -Zh[a, k], -Zl[a, k]
            elif k == 0:
                sh, sl = dd_half_power(Zh[a, 0], Zl[a, 0], twice[i])
            elif Zh[a, 0] == 0.0:
                sh, sl = 0.0, 0.0            # as in exotides.core.pow_mc_c
            else:
                # w = u^c: k u_0 w_k = sum_{j<k} (c (k - j) - j) w_j u_{k-j};
                # the factor is exact, c being an integer or a half-integer.
                c = 0.5 * twice[i]
                sh, sl = 0.0, 0.0
                for j in range(k):
                    qh, ql = dd_mul(Zh[i, j], Zl[i, j], Zh[a, k - j], Zl[a, k - j])
                    qh, ql = dd_mul_d(qh, ql, c * (k - j) - j)
                    sh, sl = dd_add(sh, sl, qh, ql)
                qh, ql = dd_mul_d(Zh[a, 0], Zl[a, 0], float(k))
                sh, sl = dd_div(sh, sl, qh, ql)
            Zh[i, k], Zl[i, k] = sh, sl
        kp1 = k + 1
        for v in range(n_var):
            sh, sl = dd_div_d(Zh[outputs[v], k], Zl[outputs[v], k], float(kp1))
            Xh[kp1, v], Xl[kp1, v] = sh, sl
            Zh[var_row[v], kp1], Zl[var_row[v], kp1] = sh, sl


@njit(cache=True)
def _horner(Xh, Xl, order, th, tl, outh, outl):
    for v in range(Xh.shape[1]):
        sh, sl = dd_mul(Xh[order, v], Xl[order, v], th, tl)
        for i in range(order - 1, 0, -1):
            sh, sl = dd_add(sh, sl, Xh[i, v], Xl[i, v])
            sh, sl = dd_mul(sh, sl, th, tl)
        outh[v], outl[v] = dd_add(Xh[0, v], Xl[0, v], sh, sl)


# ---------------------------------------------------------------------------
# Python interface
# ---------------------------------------------------------------------------

def to_dd(x):
    """
    ``(hi, lo)`` of a ``gmpy2.mpfr`` (rounded to double-double), or of a
    number read as the decimal it prints as (0.1 is 1/10).
    """
    if HAS_GMPY2 and isinstance(x, gmpy2.mpfr):
        hi = float(x)
        with dd_context():
            return hi, float(x - hi)
    exact = Fraction(str(x))
    hi = float(exact)
    return hi, float(exact - Fraction(hi))


def _dd_array(values):
    return np.array([to_dd(x) for x in values], dtype=np.float64).reshape(-1, 2).T.copy()


def _encode(tape, outputs, nvar):
    """Array form of a tape for ``_tape_coefficients`` (a tuple), with its constants in double-double."""
    unsupported = set()
    for kind, _, extra in tape.ops:
        if kind in ("exp", "log", "sin", "cos"):
            unsupported.add(kind)
        elif kind == "pow" and not (float(2 * extra).is_integer() and abs(extra) <= 64):
            unsupported.add(f"** {extra}")
    if unsupported:
        raise ValueError(f"the right-hand side uses {', '.join(sorted(unsupported))}, not available in "
                         "double-double arithmetic (only + - * / and integer or half-integer powers); "
                         "use gmpy2.mpfr")
    enc = EncodedTape(tape, outputs, nvar)
    n = len(tape.ops)
    twice = np.zeros(n, dtype=np.int64)
    ch, cl = np.zeros(n), np.zeros(n)
    for i, (kind, _, extra) in enumerate(tape.ops):
        if kind == "pow":
            twice[i] = int(2 * extra)
        elif kind == "const":
            ch[i], cl[i] = to_dd(extra)
    return (enc.opcode, enc.arg0, enc.arg1, twice, enc.index, enc.is_const, enc.const_nodes, enc.series_nodes,
            enc.var_row, enc.time_row, enc.outputs, ch, cl)


def traced_generator(series, p):
    """The traced generator behind ``series`` for the parameters ``p`` (module docstring)."""
    while not hasattr(series, "tape"):
        if isinstance(series, functools.partial):
            series = series.func
        elif hasattr(series, "generator_for"):
            series = series.generator_for(p)
        else:
            raise TypeError("precision='dd' needs a traced series generator (exotides.generic.make_mincseries or "
                            "exotides.forces.make_nbody_mincseries)")
    return series


class DoubleDoubleSeries:
    """
    Taylor series of one integration in double-double. A state is an array
    of shape ``(2, nvar)``: the high parts and the low parts.

    Attributes
    ----------
    hi, lo : ndarray, shape (maxord + 1, nvar)
        Coefficients of the state computed by the last ``expand``.
    """

    def __init__(self, series, p, nvar, npar, maxord):
        if not HAS_NUMBA:
            raise ValueError("precision='dd' requires Numba")
        series = traced_generator(series, p)
        if series.nvar != nvar or series.npar != npar or len(p) != npar:
            raise ValueError(f"the series generator has {series.nvar} variables and {series.npar} parameters; "
                             f"got nvar={nvar}, npar={npar} and {len(p)} parameters")
        # Encoded once per trace.
        self.tape = getattr(series.tape, "_dd_encoded", None)
        if self.tape is None:
            self.tape = series.tape._dd_encoded = _encode(series.tape, series.outputs, nvar)
        self.nvar = nvar
        self.hi, self.lo = np.zeros((2, maxord + 1, nvar))
        self._nodes = np.zeros((2, len(series.tape.ops), maxord + 1))
        ph, pl = _dd_array(p)
        self._compiled(_tape_constants, *self._nodes, self.tape, ph, pl)

    @staticmethod
    def _compiled(function, *args):
        try:
            function(*args)
        except ZeroDivisionError as exc:
            raise FloatingPointError("division by zero in the right-hand side: the solution is at a singularity "
                                     "(two bodies at the same point, in an N-body problem)") from exc

    def state(self, values):
        """State from floats (read as decimals) or ``gmpy2.mpfr`` values."""
        if len(values) != self.nvar:
            raise ValueError(f"the initial state must have {self.nvar} components, got {len(values)}")
        return _dd_array(values)

    def expand(self, t, state, order):
        """Coefficients 1..order at time ``t`` (``gmpy2.mpfr``) and ``state``."""
        self.hi[0], self.lo[0] = state
        th = float(t)
        self._compiled(_tape_coefficients, self.hi, self.lo, order, th, float(t - th), *self._nodes, self.tape)

    def evaluate(self, offset, order):
        """State at ``offset`` (float or ``gmpy2.mpfr``) from the expansion point."""
        th = float(offset)
        out = np.empty((2, self.nvar))
        _horner(self.hi, self.lo, order, th, float(offset - th), out[0], out[1])
        return out

    @staticmethod
    def to_mpfr(states):
        """``gmpy2.mpfr`` array (current context) of states of shape ``(..., 2, nvar)``."""
        hi, lo = states[..., 0, :], states[..., 1, :]
        out = np.empty(hi.size, dtype=object)
        mpfr = gmpy2.mpfr
        out[:] = [mpfr(h) + low for h, low in zip(hi.ravel().tolist(), lo.ravel().tolist())]
        return out.reshape(hi.shape)


def solve_dd(series, v_init, p_init=(), tini=0.0, tend=10.0, dt=0.1, tolrel=1e-30, tolabs=1e-30,
             minord=8, maxord=60, times=None, **options):
    """
    Integrate in double-double: ``TidesSolver(series, ..., precision="dd")``
    with tolerances that suit the arithmetic, in one call.

    ``series`` is a generator from ``exotides.generic.make_mincseries`` or
    ``exotides.forces.make_nbody_mincseries``, or ``nbody_mincseries``. The
    times are read as decimals too; ``times``, a list of output times, replaces
    ``tend`` and ``dt``. ``options`` go to ``TidesSolver``
    (``error_groups``, ...); create the solver yourself for its events and
    statistics.

    Returns ``(t, states)`` as arrays of 128-bit ``gmpy2.mpfr``.
    """
    if not HAS_GMPY2:
        raise ValueError("solve_dd requires gmpy2")
    solver = TidesSolver(series, nvar=len(v_init), npar=len(p_init), tolrel=tolrel, tolabs=tolabs,
                         minord=minord, maxord=maxord, precision="dd", **options)
    with dd_context():
        tini, tend, dt = to_mpfr(tini), to_mpfr(tend), to_mpfr(dt)
        if times is not None:
            tend, dt, times = None, None, [to_mpfr(t) for t in times]
    return solver.solve(v_init, p_init, tini, tend, dt, times=times)
