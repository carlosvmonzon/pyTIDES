"""
exotides/generic/tracing.py

Operation tracing for the generic Taylor-series generator (exotides/generic/mincseries.py).

A right-hand side ``f(t, y, p)`` written as ordinary Python is evaluated once
with ``Traced`` placeholders instead of numbers. Every arithmetic operation
and elementary function applied to them is recorded on a ``Tape`` as one
elementary operation -- the decomposition that MathTIDES performs
symbolically for the original TIDES -- which ``exotides.generic`` then
replays order by order with the Taylor recurrences of ``exotides.core``.

Supported operations
--------------------
- ``+``, ``-``, ``*``, ``/`` between traced values and/or numbers, and unary
  minus;
- ``**`` with a numeric exponent (non-negative integer exponents become
  repeated products; any other numeric exponent uses the constant-power
  recurrence, which needs a nonzero base) or a traced exponent
  (``x**y = exp(y*log(x))``);
- ``sin``, ``cos``, ``tan``, ``exp``, ``log`` and ``sqrt``, either as the
  functions of this module or through NumPy's ufuncs on traced values
  (``np.sin(x)`` calls ``x.sin()``).

Anything that needs the *value* of a traced quantity -- comparisons, ``if``,
``abs``, ``min``/``max``, ``float()`` -- cannot be traced and raises
``TypeError``: the right-hand side must be a fixed sequence of operations.

Identical operations on identical operands are recorded once (common
subexpressions are shared), and operations whose operands are all constants
(numbers and parameters) are marked constant, so they are evaluated once per
step instead of at every Taylor order.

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
import numbers

from ..core import HAS_GMPY2, gmpy2, _cos, _exp, _log, _sin


# Operation kinds whose operands are themselves nodes of the tape. The
# remaining kinds ("time", "var", "param", "const") are inputs.
UNARY = ("neg", "pow", "exp", "log", "sin", "cos")
BINARY = ("add", "sub", "mul", "div")


class Tape:
    """
    Ordered record of elementary operations.

    Each node is ``(kind, args, extra)``: ``args`` are the indices of its
    operand nodes and ``extra`` is a kind-specific constant (the exponent of
    "pow", the value of "const", the index of "var"/"param"). Nodes are
    stored in creation order, which is a valid evaluation order because an
    operation can only be recorded after its operands.
    """

    def __init__(self):
        self.ops = []
        self.const = []
        self.partner = {}
        self._index = {}

    def add(self, kind, args=(), extra=None, const=None):
        """Record an operation (or return the existing identical one) and return its index."""
        key = (kind, args, extra)
        if key in self._index:
            return self._index[key]
        if const is None:
            const = bool(args) and all(self.const[a] for a in args)
        idx = len(self.ops)
        self.ops.append(key)
        self.const.append(const)
        self._index[key] = idx
        return idx

    def constant(self, value):
        """Index of a constant node holding the number ``value``."""
        return self.add("const", (), value, const=True)

    def sincos(self, arg):
        """
        Indices of the coupled sin/cos nodes of ``arg``: the recurrence of
        each needs the other's lower-order coefficients, so they are always
        recorded together.
        """
        s = self.add("sin", (arg,))
        c = self.add("cos", (arg,))
        self.partner[s] = c
        self.partner[c] = s
        return s, c


def _is_number(value):
    return isinstance(value, numbers.Number) or (HAS_GMPY2 and isinstance(value, gmpy2.mpfr))


class Symbolic:
    """
    What the values given to a right-hand side being traced have in common
    (``Traced`` and ``exotides.analysis._autodiff.Dual``): the functions derived from
    others, and an error for whatever needs a numerical value.
    """

    __slots__ = ()
    _traceable = True

    def __pos__(self):
        return self

    def __rpow__(self, base):
        if not _is_number(base):
            return NotImplemented
        return (self * _log(base)).exp()

    def tan(self):
        return self.sin() / self.cos()

    def sqrt(self):
        return self ** 0.5

    def _untraceable(self, *args):
        raise TypeError(
            "this operation needs the value of a traced quantity (comparison, "
            "if, abs, float, ...); the right-hand side must be a fixed "
            "sequence of arithmetic operations and elementary functions"
        )

    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = _untraceable
    __bool__ = __float__ = __int__ = __abs__ = _untraceable

    __hash__ = object.__hash__


class Traced(Symbolic):
    """
    Placeholder for a quantity of the right-hand side being traced. It
    supports arithmetic and elementary functions, recording each operation
    on its ``Tape``; it holds no numerical value.
    """

    __slots__ = ("tape", "idx")
    # Make NumPy defer to our reflected operators (e.g. 2.0 * x with x Traced).
    __array_priority__ = 1000

    def __init__(self, tape, idx):
        self.tape = tape
        self.idx = idx

    # ---- helpers -----------------------------------------------------------

    def _node(self, other):
        if isinstance(other, Traced):
            if other.tape is not self.tape:
                raise ValueError("cannot combine values traced on different tapes")
            return other.idx
        if _is_number(other):
            return self.tape.constant(other)
        return None

    def _new(self, kind, args, extra=None):
        return Traced(self.tape, self.tape.add(kind, args, extra))

    def _binary(self, kind, other, reflected=False):
        node = self._node(other)
        if node is None:
            return NotImplemented
        args = (node, self.idx) if reflected else (self.idx, node)
        return self._new(kind, args)

    # ---- arithmetic --------------------------------------------------------

    def __add__(self, other):
        if _is_number(other) and other == 0:
            return self
        return self._binary("add", other)

    def __radd__(self, other):
        if _is_number(other) and other == 0:
            return self
        return self._binary("add", other, reflected=True)

    def __sub__(self, other):
        if _is_number(other) and other == 0:
            return self
        return self._binary("sub", other)

    def __rsub__(self, other):
        if _is_number(other) and other == 0:
            return -self
        return self._binary("sub", other, reflected=True)

    def __mul__(self, other):
        if _is_number(other) and other == 1:
            return self
        return self._binary("mul", other)

    def __rmul__(self, other):
        if _is_number(other) and other == 1:
            return self
        return self._binary("mul", other, reflected=True)

    def __truediv__(self, other):
        if _is_number(other) and other == 1:
            return self
        return self._binary("div", other)

    def __rtruediv__(self, other):
        return self._binary("div", other, reflected=True)

    def __neg__(self):
        return self._new("neg", (self.idx,))

    def __pow__(self, exponent):
        if isinstance(exponent, Traced):
            return (exponent * self.log()).exp()
        if not _is_number(exponent):
            return NotImplemented
        if float(exponent) == int(exponent) and int(exponent) >= 0:
            # Non-negative integer powers are repeated products: unlike the
            # constant-power recurrence, they also work for a zero base.
            n = int(exponent)
            if n == 0:
                return Traced(self.tape, self.tape.constant(1))
            result, base = None, self
            while n:
                if n & 1:
                    result = base if result is None else result * base
                n >>= 1
                if n:
                    base = base * base
            return result
        return self._new("pow", (self.idx,), exponent)

    # ---- elementary functions (also reached through NumPy ufuncs) ----------

    def exp(self):
        return self._new("exp", (self.idx,))

    def log(self):
        return self._new("log", (self.idx,))

    def sin(self):
        return Traced(self.tape, self.tape.sincos(self.idx)[0])

    def cos(self):
        return Traced(self.tape, self.tape.sincos(self.idx)[1])

    def __repr__(self):
        kind, args, extra = self.tape.ops[self.idx]
        return f"Traced(#{self.idx}: {kind}{args}{'' if extra is None else f', {extra!r}'})"


# ---------------------------------------------------------------------------
# Elementary functions usable on both traced values and plain numbers
# ---------------------------------------------------------------------------

def _traceable(x):
    # Symbolic values.
    return getattr(x, "_traceable", False)


def sin(x):
    return x.sin() if _traceable(x) else _sin(x)


def cos(x):
    return x.cos() if _traceable(x) else _cos(x)


def tan(x):
    return x.tan() if _traceable(x) else _sin(x) / _cos(x)


def exp(x):
    return x.exp() if _traceable(x) else _exp(x)


def log(x):
    return x.log() if _traceable(x) else _log(x)


def sqrt(x):
    if _traceable(x):
        return x.sqrt()
    if HAS_GMPY2 and isinstance(x, gmpy2.mpfr):
        return gmpy2.sqrt(x)
    return math.sqrt(x)
