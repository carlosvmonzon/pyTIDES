"""
exotides/generic/mincseries.py

Generic Taylor-series generator: turns a right-hand side written as ordinary
Python into a ``mincseries`` function for ``exotides.core.TidesSolver``.

This plays the role that MathTIDES plays for the original TIDES. Instead of
decomposing ``f(t, y, p)`` symbolically and writing problem-specific C or
Fortran code, the right-hand side is traced once (exotides/generic/tracing.py): the
sequence of elementary operations it performs is recorded, and the generated
``mincseries`` replays that sequence at every Taylor order with the
recurrences of exotides/core.py (``mul_mc``, ``div_mc``, ``pow_mc_c``,
``exp_mc``, ``log_mc``, ``sin_mc``/``cos_mc``). The N-body problem is a
particular case: in pure Python a generated generator runs about as fast as
the hand-written ``exotides.nbody.nbody_mincseries``, which is kept for its
Numba path (docs/design-notes.md, section 4).

Example (the Lorenz system)::

    from exotides.core import TidesSolver
    from exotides.generic import make_mincseries

    def lorenz(t, y, p):
        x, yy, z = y
        sigma, rho, beta = p
        return [sigma * (yy - x), x * (rho - z) - yy, x * yy - beta * z]

    f = make_mincseries(lorenz, nvar=3, npar=3)
    solver = TidesSolver(mincseries_func=f, nvar=3, npar=3)

Works in double precision and, with ``gmpy2.mpfr`` state and parameters, in
arbitrary precision. See exotides/generic/tracing.py for what a right-hand side may
contain.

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

from .._fast_nbody import check_core
from ..core import (
    HAS_GMPY2,
    gmpy2,
    to_mpfr,
    _cos,
    _exp,
    _log,
    _sin,
    mul_mc,
    div_mc,
    pow_mc_c,
    exp_mc,
    log_mc,
    sin_mc,
    cos_mc,
)
from .tracing import Tape, Traced
from . import _fast_tape


def trace(rhs, nvar, npar=0):
    """
    Trace ``rhs(t, y, p)`` and return ``(tape, outputs)``, where ``outputs``
    holds the tape index of each of the ``nvar`` derivatives.

    ``rhs`` receives the time, a list of ``nvar`` state variables and a list
    of ``npar`` parameters, all as ``Traced`` placeholders, and must return
    ``nvar`` expressions built from them (plain numbers are allowed, e.g. a
    zero derivative).
    """
    tape = Tape()
    t = Traced(tape, tape.add("time", const=False))
    y = [Traced(tape, tape.add("var", (), j, const=False)) for j in range(nvar)]
    p = [Traced(tape, tape.add("param", (), j, const=True)) for j in range(npar)]

    result = list(rhs(t, y, p))
    if len(result) != nvar:
        raise ValueError(f"rhs returned {len(result)} derivatives, expected nvar={nvar}")

    outputs = []
    for j, value in enumerate(result):
        if isinstance(value, Traced):
            if value.tape is not tape:
                raise ValueError(f"derivative {j} was not built from the traced arguments")
            outputs.append(value.idx)
        else:
            try:
                outputs.append(tape.constant(value))
            except TypeError as exc:
                raise TypeError(f"derivative {j} is neither a traced value nor a number: {value!r}") from exc
    return tape, outputs


def make_mincseries(rhs, nvar, npar=0, use_numba=None):
    """
    Build a ``mincseries(t, v, p, XVAR, ORDER, MO)`` function for
    ``TidesSolver`` from a right-hand side written as ordinary Python.

    Parameters
    ----------
    rhs : callable
        ``rhs(t, y, p)`` returning the ``nvar`` derivatives ``dy/dt`` (see
        ``trace`` and exotides/generic/tracing.py for what it may contain).
    nvar, npar : int
        Number of state variables and of parameters. Pass the same values
        to ``TidesSolver``.
    use_numba : bool, "scalar", "vectorized" or None
        Double-precision states are replayed by the compiled tape
        interpreter of exotides/generic/_fast_tape.py when Numba is installed
        (``None``, the default, or ``True``, which raises without Numba);
        ``False`` keeps the pure-Python replay. ``gmpy2.mpfr`` states always
        use the pure-Python replay. Both give the same coefficients up to
        rounding. ``"scalar"`` or ``"vectorized"`` is like ``True`` and picks
        one of the two versions of the interpreter, one operation after
        another or equal operations several at once; they give the same
        coefficients bit by bit, and otherwise the choice is automatic.

    Returns
    -------
    callable
        The series generator, with attributes ``nvar``, ``npar``,
        ``n_operations`` (the length of the recorded operation list) and
        ``tape``/``outputs`` (the trace).
    """
    tape, outputs = trace(rhs, nvar, npar)
    return mincseries_from_tape(tape, outputs, nvar, npar, use_numba=use_numba)


def mincseries_from_tape(tape, outputs, nvar, npar=0, use_numba=None):
    """
    ``make_mincseries`` for an already recorded tape (see ``trace``): the
    tape's node ``outputs[j]`` is the derivative of state variable j.
    """
    check_core(use_numba)
    if use_numba and not _fast_tape.HAS_NUMBA:
        raise ValueError(f"use_numba={use_numba!r} requested but numba is not installed")
    compiled = _fast_tape.HAS_NUMBA if use_numba is None else bool(use_numba)
    encoded = []   # built on first double-precision call
    ops = tape.ops
    is_const = tape.const
    partner = tape.partner

    # Nodes evaluated at every Taylor order: everything except the inputs
    # (time, state variables) and the constant nodes, which are evaluated
    # once per call.
    series_nodes = [i for i, (kind, _, _) in enumerate(ops)
                    if kind not in ("time", "var") and not is_const[i]]
    const_nodes = [i for i in range(len(ops)) if is_const[i]]

    def mincseries(t, v, p, XVAR, ORDER, MO):
        is_mpfr = HAS_GMPY2 and (
            any(isinstance(x, gmpy2.mpfr) for x in v)
            or any(isinstance(x, gmpy2.mpfr) for x in p)
        )
        if compiled and not is_mpfr:
            if not encoded:
                encoded.append(_fast_tape.encode(tape, outputs, nvar, use_numba))
            _fast_tape.run_tape(encoded[0], t, v, p, XVAR, ORDER, MO)
            return
        zero = gmpy2.mpfr("0.0") if is_mpfr else 0.0
        one = gmpy2.mpfr("1.0") if is_mpfr else 1.0

        XVAR[: ORDER + 1, :] = zero
        XVAR[0, 0] = t
        XVAR[1, 0] = one
        for j in range(nvar):
            XVAR[0, j + 1] = v[j]

        XX = np.empty((len(ops), MO + 1), dtype=object if is_mpfr else np.float64)
        XX.fill(zero)

        # Coefficient array of every node: the inputs read their columns of
        # XVAR directly (a state variable's coefficient k+1 becomes available
        # as soon as it is written below), the rest use their own row of XX.
        coef = [XX[i] for i in range(len(ops))]
        for i, (kind, _, extra) in enumerate(ops):
            if kind == "time":
                coef[i] = XVAR[:, 0]
            elif kind == "var":
                coef[i] = XVAR[:, extra + 1]

        # Constant nodes: only their order-0 coefficient is nonzero.
        for i in const_nodes:
            kind, args, extra = ops[i]
            if kind == "const":
                value = to_mpfr(extra) if is_mpfr else extra
            elif kind == "param":
                value = p[extra]
            else:
                a = [coef[arg][0] for arg in args]
                value = _scalar(kind, a, extra, is_mpfr)
            coef[i][0] = value

        # Exponents of constant-power nodes, at the working precision.
        exponents = {i: (to_mpfr(ops[i][2]) if is_mpfr else float(ops[i][2]))
                     for i in series_nodes if ops[i][0] == "pow"}

        for k in range(ORDER):
            for i in series_nodes:
                kind, args, _ = ops[i]
                w = coef[i]
                a = coef[args[0]]
                if kind == "add":
                    w[k] = a[k] + coef[args[1]][k]
                elif kind == "sub":
                    w[k] = a[k] - coef[args[1]][k]
                elif kind == "mul":
                    b = coef[args[1]]
                    if is_const[args[0]]:
                        w[k] = a[0] * b[k]
                    elif is_const[args[1]]:
                        w[k] = a[k] * b[0]
                    else:
                        w[k] = mul_mc(a, b, k)
                elif kind == "div":
                    b = coef[args[1]]
                    if is_const[args[1]]:
                        w[k] = a[k] / b[0]
                    else:
                        w[k] = div_mc(a, b, w, k)
                elif kind == "neg":
                    w[k] = -a[k]
                elif kind == "pow":
                    w[k] = pow_mc_c(a, exponents[i], w, k)
                elif kind == "exp":
                    w[k] = exp_mc(a, w, k)
                elif kind == "log":
                    w[k] = log_mc(a, w, k)
                elif kind == "sin":
                    w[k] = sin_mc(a, coef[partner[i]], k)
                elif kind == "cos":
                    w[k] = cos_mc(a, coef[partner[i]], k)
                else:
                    raise ValueError(f"unknown operation {kind!r}")

            # y^[k+1] = f^[k] / (k+1). Writing XVAR also hands the new
            # state coefficient to the next order through the column views.
            kp1 = k + 1
            for j, out in enumerate(outputs):
                XVAR[kp1, j + 1] = coef[out][k] / kp1

    mincseries.nvar = nvar
    mincseries.npar = npar
    mincseries.n_operations = len(ops)
    mincseries.tape = tape
    mincseries.outputs = outputs
    return mincseries


def _scalar(kind, a, extra, is_mpfr):
    """Value of an operation whose operands are all constants."""
    if kind == "add":
        return a[0] + a[1]
    if kind == "sub":
        return a[0] - a[1]
    if kind == "mul":
        return a[0] * a[1]
    if kind == "div":
        return a[0] / a[1]
    if kind == "neg":
        return -a[0]
    if kind == "pow":
        return a[0] ** (to_mpfr(extra) if is_mpfr else extra)
    if kind == "exp":
        return _exp(a[0])
    if kind == "log":
        return _log(a[0])
    if kind == "sin":
        return _sin(a[0])
    if kind == "cos":
        return _cos(a[0])
    raise ValueError(f"unknown operation {kind!r}")
