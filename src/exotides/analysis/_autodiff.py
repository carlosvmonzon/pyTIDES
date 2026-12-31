"""
exotides/analysis/_autodiff.py

Forward-mode automatic differentiation of right-hand sides being traced
(exotides/generic/tracing.py), with any number of derivatives in one pass: the
tangent dynamics J delta of several vectors (exotides/analysis/variational.py)
or the gradient of a Hamiltonian (exotides/analysis/secular.py). The
derivatives are traced operations like any other, so the Taylor recurrences
of a function and of its derivatives come out of the same generator.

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

from ..generic.tracing import Symbolic, Traced, _is_number, cos, exp, log, sin


# ---------------------------------------------------------------------------
# Arithmetic without the operations on exact zeros
# ---------------------------------------------------------------------------

def is_zero(x):
    return _is_number(x) and x == 0


def add(a, b):
    if is_zero(a):
        return b
    return a if is_zero(b) else a + b


def mul(a, b):
    return 0.0 if is_zero(a) or is_zero(b) else a * b


# The derivatives of a value are a dict {key: derivative} without the zero ones.

def _sum(a, b):
    out = dict(a)
    for key, x in b.items():
        out[key] = out[key] + x if key in out else x
    return out


def _difference(a, b):
    out = dict(a)
    for key, x in b.items():
        out[key] = out[key] - x if key in out else -x
    return out


def _scaled(a, factor):
    return {} if is_zero(factor) else {key: x * factor for key, x in a.items()}


class Dual(Symbolic):
    """
    A value ``val`` (traced, or a number) with its derivatives ``dots``, a
    dict ``{key: derivative}`` where a missing key means zero. Supports the
    operations of exotides/generic/tracing.py with their differentiation rules.
    """

    __slots__ = ("val", "dots")
    __array_priority__ = 1001

    def __init__(self, val, dots=None):
        self.val = val
        self.dots = {} if dots is None else dots

    @classmethod
    def lift(cls, x):
        """``x`` as a ``Dual`` (without derivatives if it is not one), or None if it is not a scalar."""
        if isinstance(x, cls):
            return x
        return cls(x) if isinstance(x, Traced) or _is_number(x) else None

    def __add__(self, other):
        o = self.lift(other)
        return NotImplemented if o is None else Dual(self.val + o.val, _sum(self.dots, o.dots))

    __radd__ = __add__

    def __sub__(self, other):
        o = self.lift(other)
        return NotImplemented if o is None else Dual(self.val - o.val, _difference(self.dots, o.dots))

    def __rsub__(self, other):
        o = self.lift(other)
        return NotImplemented if o is None else o - self

    def __mul__(self, other):
        o = self.lift(other)
        if o is None:
            return NotImplemented
        return Dual(self.val * o.val, _sum(_scaled(self.dots, o.val), _scaled(o.dots, self.val)))

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = self.lift(other)
        if o is None:
            return NotImplemented
        q = self.val / o.val
        return Dual(q, {key: x / o.val for key, x in _difference(self.dots, _scaled(o.dots, q)).items()})

    def __rtruediv__(self, other):
        o = self.lift(other)
        return NotImplemented if o is None else o / self

    def __neg__(self):
        return Dual(-self.val, {key: -x for key, x in self.dots.items()})

    def __pow__(self, exponent):
        if isinstance(exponent, (Dual, Traced)):
            return (exponent * self.log()).exp()
        if not _is_number(exponent):
            return NotImplemented
        if exponent == 0:
            return Dual(1.0)
        if exponent == 1:
            return self
        value = self.val ** exponent
        if float(exponent) == int(exponent) and int(exponent) > 0:
            # Repeated products also work for a zero base.
            slope = int(exponent) * self.val ** (int(exponent) - 1)
        else:
            slope = exponent * (value / self.val)
        return Dual(value, _scaled(self.dots, slope))

    def exp(self):
        value = exp(self.val)
        return Dual(value, _scaled(self.dots, value))

    def log(self):
        return Dual(log(self.val), {key: x / self.val for key, x in self.dots.items()})

    def sin(self):
        return Dual(sin(self.val), _scaled(self.dots, cos(self.val)))

    def cos(self):
        return Dual(cos(self.val), _scaled(self.dots, -sin(self.val)))


def gradient(function, y):
    """Gradient of the scalar ``function(y)`` at ``y``, a list (0.0 where it does not depend on a component)."""
    result = Dual.lift(function([Dual(x, {k: 1.0}) for k, x in enumerate(y)]))
    return [result.dots.get(k, 0.0) for k in range(len(y))]
