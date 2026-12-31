"""
exotides/generic/_fast_tape.py

Numba interpreter for the operation tapes of exotides.generic.make_mincseries.

A tape (exotides/generic/tracing.py) is encoded as integer and float arrays -- one
opcode, two operand indices, a constant and a partner index per node -- and
a single generic, JIT-compiled function replays it at every Taylor order
with float64 versions of the recurrences of exotides/core.py. The function
does not depend on the system, so it is compiled once and cached on disk:
any right-hand side (the EIH equations, oblate bodies, user forces, the
variational equations) runs compiled without a compilation step of its own.

There are two such functions, with the same results bit by bit. The scalar
one takes the operations one after another. The vectorized one takes them in
groups of equal operations that do not depend on each other (``GroupedTape``),
so that the compiler processes several at once: with the EIH equations, whose
pairs and triples of bodies repeat the same operations, it is several times
faster, while with a handful of operations the groups are not worth their
cost. ``encode`` chooses by the mean size of the groups.

Float64 only; arbitrary precision keeps the pure-Python replay in
exotides/generic/mincseries.py. Numba is optional: without it ``HAS_NUMBA`` is False
and nothing here is compiled.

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

from .._fast_nbody import check_core

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

# Opcodes. Inputs first, then operations (same names as exotides/generic/tracing.py).
OPCODES = {
    "time": 0, "var": 1, "param": 2, "const": 3,
    "add": 4, "sub": 5, "mul": 6, "div": 7, "neg": 8,
    "pow": 9, "exp": 10, "log": 11, "sin": 12, "cos": 13,
}


class EncodedTape:
    """Array form of a tape, ready for ``run_tape``."""

    def __init__(self, tape, outputs, nvar):
        ops = tape.ops
        n = len(ops)
        self.n_nodes = n
        self.opcode = np.empty(n, dtype=np.int64)
        self.arg0 = np.full(n, -1, dtype=np.int64)
        self.arg1 = np.full(n, -1, dtype=np.int64)
        self.value = np.zeros(n, dtype=np.float64)     # const value / pow exponent
        self.index = np.full(n, -1, dtype=np.int64)    # var/param index
        self.partner = np.full(n, -1, dtype=np.int64)  # sin <-> cos
        self.is_const = np.array(tape.const, dtype=np.bool_)
        var_row = np.full(nvar, -1, dtype=np.int64)
        time_row = -1
        for i, (kind, args, extra) in enumerate(ops):
            self.opcode[i] = OPCODES[kind]
            if len(args) > 0:
                self.arg0[i] = args[0]
            if len(args) > 1:
                self.arg1[i] = args[1]
            if kind == "const":
                self.value[i] = float(extra)
            elif kind == "pow":
                self.value[i] = float(extra)
            elif kind in ("var", "param"):
                self.index[i] = extra
                if kind == "var":
                    var_row[extra] = i
            elif kind == "time":
                time_row = i
            if i in tape.partner:
                self.partner[i] = tape.partner[i]
        self.var_row = var_row
        self.time_row = time_row
        self.outputs = np.array(outputs, dtype=np.int64)
        self.const_nodes = np.array([i for i in range(n) if tape.const[i]], dtype=np.int64)
        self.series_nodes = np.array(
            [i for i, (kind, _, _) in enumerate(ops) if kind not in ("time", "var") and not tape.const[i]],
            dtype=np.int64)
        self._buffers = {}

    def buffer(self, MO):
        buf = self._buffers.get(MO)
        if buf is None:
            buf = np.empty((self.n_nodes, MO + 1), dtype=np.float64)
            self._buffers[MO] = buf
        return buf


# Operations of a GroupedTape besides those of OPCODES: product and quotient
# by a constant node (arg1), which need no convolution.
_CONST_MUL, _CONST_DIV = 20, 21
_WITHOUT_CONVOLUTION = (4, 5, 8, _CONST_MUL, _CONST_DIV)

#: Largest group of convolutions: more would not fit in the fastest cache.
_MAX_GROUP = 64

#: Mean number of convolutions per group from which ``encode`` takes the
#: vectorized core. Measured with AVX2 on some forty systems: it is slower below
#: 7, even around 7-8 (three or four bodies) and up to 5 times faster above.
MIN_MEAN_GROUP = 8.0


class GroupedTape:
    """
    An ``EncodedTape`` with its operations in groups of equal ones that do
    not depend on each other, for the vectorized core. The nodes are
    renumbered so that those of a group are contiguous.
    """

    def __init__(self, enc):
        kinds, args = {}, {}
        for i in map(int, enc.series_nodes):
            kind, a, b = int(enc.opcode[i]), int(enc.arg0[i]), int(enc.arg1[i])
            if kind == OPCODES["mul"] and enc.is_const[a]:
                kind, a, b = _CONST_MUL, b, a
            elif kind == OPCODES["mul"] and enc.is_const[b]:
                kind = _CONST_MUL
            elif kind == OPCODES["div"] and enc.is_const[b]:
                kind = _CONST_DIV
            kinds[i], args[i] = kind, (a, b)
        groups = self._schedule(kinds, args)

        # New numbers: inputs and constants first, then group after group.
        n = enc.n_nodes
        order = [i for i in range(n) if i not in kinds] + [i for _, nodes in groups for i in nodes]
        new = np.empty(n + 1, dtype=np.int64)
        new[order] = np.arange(n)
        new[-1] = -1                  # absent operands stay -1
        self.n_nodes = n
        self.kind = np.array([kind for kind, _ in groups], dtype=np.int64)
        self.size = np.array([len(nodes) for _, nodes in groups], dtype=np.int64)
        self.start = n - len(kinds) + np.cumsum(self.size) - self.size
        self.arg0 = np.full(n, -1, dtype=np.int64)
        self.arg1 = np.full(n, -1, dtype=np.int64)
        for i, (a, b) in args.items():
            # sin and cos read the lower orders of each other.
            self.arg0[new[i]], self.arg1[new[i]] = new[a], new[enc.partner[i] if enc.partner[i] >= 0 else b]
        self.value = np.empty(n)
        self.value[new[:n]] = enc.value

        # Columns of every group of convolutions in the buffers of histories.
        columns = np.array([0 if kind in _WITHOUT_CONVOLUTION else len(nodes) for kind, nodes in groups],
                           dtype=np.int64)
        self.n_columns = int(columns.sum())
        self.column = np.cumsum(columns) - columns
        self.mean_group = self.n_columns / max(1, np.count_nonzero(columns))

        c = enc.const_nodes
        self.constants = (new[c], enc.opcode[c], new[enc.arg0[c]], new[enc.arg1[c]], enc.value[c], enc.index[c])
        self.var_row = new[enc.var_row]
        self.time_row = int(new[enc.time_row])
        self.outputs = new[enc.outputs]
        self._buffers = {}

    @staticmethod
    def _schedule(kinds, args):
        """
        ``[(kind, nodes), ...]`` in an order that respects the dependencies:
        first whatever can be done without a convolution, then the kind of
        convolution with most nodes ready, so that the groups are large.
        """
        users = {i: [] for i in kinds}
        missing = {}
        for i, operands in args.items():
            operands = {a for a in operands if a in kinds}
            missing[i] = len(operands)
            for a in operands:
                users[a].append(i)
        ready = {}
        for i, count in missing.items():
            if count == 0:
                ready.setdefault(kinds[i], []).append(i)
        groups = []
        while ready:
            kind = max([k for k in ready if k in _WITHOUT_CONVOLUTION] or ready, key=lambda k: len(ready[k]))
            nodes = ready.pop(kind)
            width = len(nodes) if kind in _WITHOUT_CONVOLUTION else _MAX_GROUP
            groups.extend((kind, nodes[j:j + width]) for j in range(0, len(nodes), width))
            for i in nodes:
                for user in users[i]:
                    missing[user] -= 1
                    if missing[user] == 0:
                        ready.setdefault(kinds[user], []).append(user)
        return groups

    def buffers(self, MO):
        """Coefficients ``X[k, node]`` and the two histories of the convolutions."""
        buf = self._buffers.get(MO)
        if buf is None:
            size = self.n_columns * (MO + 1)
            # Only the order 0 of the constants is ever written: the others stay zero.
            buf = self._buffers[MO] = (np.zeros((MO + 1, self.n_nodes)), np.zeros(size), np.zeros(size))
        return buf


def encode(tape, outputs, nvar, use_numba=None):
    """
    The tape for ``run_tape``: an ``EncodedTape`` (scalar core) or a
    ``GroupedTape`` (vectorized core), as ``use_numba`` says if it is
    ``"scalar"`` or ``"vectorized"``, else by the size of the groups.
    """
    check_core(use_numba)
    enc = EncodedTape(tape, outputs, nvar)
    if use_numba == "scalar":
        return enc
    grouped = GroupedTape(enc)
    return grouped if use_numba == "vectorized" or grouped.mean_group >= MIN_MEAN_GROUP else enc


if HAS_NUMBA:

    @njit(cache=True)
    def _mul(u, v, k):
        w = u[0] * v[k]
        for j in range(1, k + 1):
            w += u[j] * v[k - j]
        return w

    @njit(cache=True)
    def _div(u, v, w, k):
        ww = u[k]
        for j in range(1, k + 1):
            ww -= v[j] * w[k - j]
        return ww / v[0]

    @njit(cache=True)
    def _pow(u, c, w, k):
        if k == 0:
            return u[0] ** c
        if u[0] != 0.0:
            ww = c * k * w[0] * u[k]
            for j in range(1, k):
                ww += (c * (k - j) - j) * w[j] * u[k - j]
            return ww / (k * u[0])
        return 0.0

    @njit(cache=True)
    def _exp(u, v, k):
        if k == 0:
            return math.exp(u[0])
        w = k * v[0] * u[k]
        for j in range(1, k):
            w += (k - j) * v[j] * u[k - j]
        return w / k

    @njit(cache=True)
    def _log(u, w, k):
        if k == 0:
            return math.log(u[0])
        ww = k * u[k]
        for j in range(1, k):
            ww -= (k - j) * u[j] * w[k - j]
        return ww / (k * u[0])

    @njit(cache=True)
    def _sin(u, c, k):
        if k == 0:
            return math.sin(u[0])
        ww = u[1] * c[k - 1]
        for j in range(2, k + 1):
            ww += j * u[j] * c[k - j]
        return ww / k

    @njit(cache=True)
    def _cos(u, s, k):
        if k == 0:
            return math.cos(u[0])
        ww = -u[1] * s[k - 1]
        for j in range(2, k + 1):
            ww -= j * u[j] * s[k - j]
        return ww / k

    @njit(cache=True)
    def _scalar(op, a, b, value):
        if op == 4:
            return a + b
        if op == 5:
            return a - b
        if op == 6:
            return a * b
        if op == 7:
            return a / b
        if op == 8:
            return -a
        if op == 9:
            return a ** value
        if op == 10:
            return math.exp(a)
        if op == 11:
            return math.log(a)
        if op == 12:
            return math.sin(a)
        return math.cos(a)

    @njit(cache=True)
    def _run(X, t, v, p, ORDER, opcode, arg0, arg1, value, index, partner, is_const,
             const_nodes, series_nodes, var_row, time_row, outputs):
        X[:, :] = 0.0
        if time_row >= 0:
            X[time_row, 0] = t
            X[time_row, 1] = 1.0
        for j in range(var_row.shape[0]):
            X[var_row[j], 0] = v[j]

        # Constant nodes: only their order-0 coefficient is nonzero.
        for s in range(const_nodes.shape[0]):
            i = const_nodes[s]
            op = opcode[i]
            if op == 3:
                X[i, 0] = value[i]
            elif op == 2:
                X[i, 0] = p[index[i]]
            else:
                a = X[arg0[i], 0]
                b = X[arg1[i], 0] if arg1[i] >= 0 else 0.0
                X[i, 0] = _scalar(op, a, b, value[i])

        for k in range(ORDER):
            for s in range(series_nodes.shape[0]):
                i = series_nodes[s]
                op = opcode[i]
                a = arg0[i]
                b = arg1[i]
                if op == 4:
                    X[i, k] = X[a, k] + X[b, k]
                elif op == 5:
                    X[i, k] = X[a, k] - X[b, k]
                elif op == 6:
                    if is_const[a]:
                        X[i, k] = X[a, 0] * X[b, k]
                    elif is_const[b]:
                        X[i, k] = X[a, k] * X[b, 0]
                    else:
                        X[i, k] = _mul(X[a], X[b], k)
                elif op == 7:
                    if is_const[b]:
                        X[i, k] = X[a, k] / X[b, 0]
                    else:
                        X[i, k] = _div(X[a], X[b], X[i], k)
                elif op == 8:
                    X[i, k] = -X[a, k]
                elif op == 9:
                    X[i, k] = _pow(X[a], value[i], X[i], k)
                elif op == 10:
                    X[i, k] = _exp(X[a], X[i], k)
                elif op == 11:
                    X[i, k] = _log(X[a], X[i], k)
                elif op == 12:
                    X[i, k] = _sin(X[a], X[partner[i]], k)
                else:
                    X[i, k] = _cos(X[a], X[partner[i]], k)
            # y^[k+1] = f^[k] / (k+1)
            kp1 = k + 1
            for j in range(var_row.shape[0]):
                X[var_row[j], kp1] = X[outputs[j], k] / kp1

    @njit(cache=True)
    def _constants(X, p, node, opcode, arg0, arg1, value, index):
        """Order-0 coefficients of the constant nodes; their other orders are zero."""
        for s in range(node.shape[0]):
            op = opcode[s]
            if op == 3:
                X[0, node[s]] = value[s]
            elif op == 2:
                X[0, node[s]] = p[index[s]]
            else:
                b = X[0, arg1[s]] if arg1[s] >= 0 else 0.0
                X[0, node[s]] = _scalar(op, X[0, arg0[s]], b, value[s])

    @njit(cache=True)
    def _check_nonzero(x):
        # The vectorized core divides without the checks of the scalar one,
        # which raises this exception.
        for m in range(x.shape[0]):
            if x[m] == 0.0:
                raise ZeroDivisionError("division by zero")

    @njit(cache=True, error_model="numpy")
    def _run_grouped(X, P, Q, ORDER, stride, kind, start, size, column, arg0, arg1, value, var_row, outputs):
        """
        The coefficients of ``_run``, bit by bit, for the groups of a
        ``GroupedTape``: ``X[k, i]`` is the order-k coefficient of node i, and
        the nodes of a group are the innermost loop of its convolutions.

        ``P`` and ``Q`` hold the two series that each convolution multiplies,
        copied from ``X`` order by order (an operand, the partner of a sine or
        cosine) or from the result itself (quotient, power, exp, log), so that
        those of a group are contiguous: its order j is at
        ``column * stride + j * size``.
        """
        x0 = X[0]
        for k in range(ORDER):
            x = X[k]
            for g in range(kind.shape[0]):
                op = kind[g]
                n = size[g]
                first = start[g]
                a = arg0[first:first + n]
                b = arg1[first:first + n]
                w = x[first:first + n]
                if op == 4:
                    for m in range(n):
                        w[m] = x[a[m]] + x[b[m]]
                    continue
                if op == 5:
                    for m in range(n):
                        w[m] = x[a[m]] - x[b[m]]
                    continue
                if op == 8:
                    for m in range(n):
                        w[m] = -x[a[m]]
                    continue
                if op == 20:
                    for m in range(n):
                        w[m] = x[a[m]] * x0[b[m]]
                    continue
                if op == 21:
                    if k == 0:
                        for m in range(n):
                            if x0[b[m]] == 0.0:
                                raise ZeroDivisionError("division by zero")
                    for m in range(n):
                        w[m] = x[a[m]] / x0[b[m]]
                    continue

                base = column[g] * stride
                p = P[base:base + stride * n]
                q = Q[base:base + stride * n]
                p0 = p[:n]
                q0 = q[:n]
                pk = p[k * n:k * n + n]
                qk = q[k * n:k * n + n]
                if op == 6:
                    for m in range(n):
                        pk[m] = x[a[m]]
                        qk[m] = x[b[m]]
                    for m in range(n):
                        w[m] = p0[m] * qk[m]
                    for j in range(1, k + 1):
                        u = p[j * n:j * n + n]
                        v = q[(k - j) * n:(k - j) * n + n]
                        for m in range(n):
                            w[m] += u[m] * v[m]
                elif op == 7:                       # p: divisor, q: quotient
                    for m in range(n):
                        pk[m] = x[b[m]]
                        w[m] = x[a[m]]
                    if k == 0:
                        _check_nonzero(p0)
                    for j in range(1, k + 1):
                        u = p[j * n:j * n + n]
                        v = q[(k - j) * n:(k - j) * n + n]
                        for m in range(n):
                            w[m] -= u[m] * v[m]
                    for m in range(n):
                        w[m] /= p0[m]
                        qk[m] = w[m]
                elif op == 9:                       # p: base, q: power
                    c = value[first:first + n]
                    for m in range(n):
                        pk[m] = x[a[m]]
                    if k == 0:
                        for m in range(n):
                            w[m] = p0[m] ** c[m]
                    else:
                        for m in range(n):
                            w[m] = c[m] * k * q0[m] * pk[m]
                        for j in range(1, k):
                            u = q[j * n:j * n + n]
                            v = p[(k - j) * n:(k - j) * n + n]
                            for m in range(n):
                                w[m] += (c[m] * (k - j) - j) * u[m] * v[m]
                        for m in range(n):
                            w[m] = w[m] / (k * p0[m]) if p0[m] != 0.0 else 0.0
                    for m in range(n):
                        qk[m] = w[m]
                elif op == 10:                      # p: exponent, q: exponential
                    for m in range(n):
                        pk[m] = x[a[m]]
                    if k == 0:
                        for m in range(n):
                            w[m] = math.exp(p0[m])
                    else:
                        for m in range(n):
                            w[m] = k * q0[m] * pk[m]
                        for j in range(1, k):
                            u = q[j * n:j * n + n]
                            v = p[(k - j) * n:(k - j) * n + n]
                            for m in range(n):
                                w[m] += (k - j) * u[m] * v[m]
                        for m in range(n):
                            w[m] /= k
                    for m in range(n):
                        qk[m] = w[m]
                elif op == 11:                      # p: argument, q: logarithm
                    for m in range(n):
                        pk[m] = x[a[m]]
                    if k == 0:
                        for m in range(n):
                            w[m] = math.log(p0[m])
                    else:
                        if k == 1:
                            _check_nonzero(p0)
                        for m in range(n):
                            w[m] = k * pk[m]
                        for j in range(1, k):
                            u = p[j * n:j * n + n]
                            v = q[(k - j) * n:(k - j) * n + n]
                            for m in range(n):
                                w[m] -= (k - j) * u[m] * v[m]
                        for m in range(n):
                            w[m] /= k * p0[m]
                    for m in range(n):
                        qk[m] = w[m]
                else:                               # p: argument, q: partner (cos of sin, sin of cos)
                    for m in range(n):
                        pk[m] = x[a[m]]
                    if k == 0:
                        for m in range(n):
                            w[m] = math.sin(p0[m]) if op == 12 else math.cos(p0[m])
                        continue
                    before = X[k - 1]
                    v = q[(k - 1) * n:(k - 1) * n + n]
                    for m in range(n):
                        v[m] = before[b[m]]
                    sign = 1.0 if op == 12 else -1.0
                    u = p[n:2 * n]
                    for m in range(n):
                        w[m] = sign * u[m] * v[m]
                    for j in range(2, k + 1):
                        u = p[j * n:j * n + n]
                        v = q[(k - j) * n:(k - j) * n + n]
                        factor = sign * j
                        for m in range(n):
                            w[m] += factor * u[m] * v[m]
                    for m in range(n):
                        w[m] /= k
            # y^[k+1] = f^[k] / (k+1)
            kp1 = k + 1
            for j in range(var_row.shape[0]):
                X[kp1, var_row[j]] = x[outputs[j]] / kp1

    def run_tape(enc, t, v, p, XVAR, ORDER, MO):
        """TIDES ``mincseries`` cycle for a tape from ``encode`` (float64)."""
        if isinstance(enc, GroupedTape):
            X, P, Q = enc.buffers(MO)
            X[0, enc.var_row] = v
            if enc.time_row >= 0:
                X[0, enc.time_row] = t
                X[1, enc.time_row] = 1.0
            _constants(X, np.asarray(p, dtype=np.float64), *enc.constants)
            _run_grouped(X, P, Q, ORDER, MO + 1, enc.kind, enc.start, enc.size, enc.column, enc.arg0, enc.arg1,
                         enc.value, enc.var_row, enc.outputs)
            XVAR[:ORDER + 1, 0] = 0.0
            XVAR[0, 0] = t
            XVAR[1, 0] = 1.0
            XVAR[:ORDER + 1, 1:len(enc.var_row) + 1] = X[:ORDER + 1, enc.var_row]
            return

        X = enc.buffer(MO)
        _run(X, float(t), np.asarray(v, dtype=np.float64), np.asarray(p, dtype=np.float64), ORDER,
             enc.opcode, enc.arg0, enc.arg1, enc.value, enc.index, enc.partner, enc.is_const,
             enc.const_nodes, enc.series_nodes, enc.var_row, enc.time_row, enc.outputs)
        XVAR[:ORDER + 1, 0] = 0.0
        XVAR[0, 0] = t
        XVAR[1, 0] = 1.0
        nvar = enc.var_row.shape[0]
        XVAR[:ORDER + 1, 1:nvar + 1] = X[enc.var_row, :ORDER + 1].T
