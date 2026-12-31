"""
exotides/core.py

Pure Python implementation of the TIDES (Taylor Integration of Differential EquationS)
Minimal Double and Multiple Precision Integrator.

Contents
--------
- to_mpfr, as_float64, vector_norm, state_context - mpfr/float64 precision
  helpers, at the scalar (to_mpfr) and array (the others) level -- shared by
  every mincseries_func (N-body, Kepler, Lorenz, ...), not just N-body, so
  they live here rather than in exotides.nbody.
- Type-agnostic scalar math helpers (_exp, _log, _sin, _cos)
- Taylor series algebra functions:
    mul_mc, div_mc, inv_mc, exp_mc, pow_mc_c, log_mc, sin_mc, cos_mc
- TidesSolver - variable-stepsize, variable-order Taylor integrator that
  supports both standard float64 (double precision) and arbitrary-precision
  floats via gmpy2 (multiple precision).

This file is a Python port of the Taylor Series Method core of the original
C TIDES library (libTIDES/dp_tides.c, mp_tides.c and minc_tides.c in the
TIDES distribution), from the TIDES project
(http://gme.unizar.es/software/tides):

    Copyright (C) 2010  A. Abad, R. Barrio, F. Blesa, M. Rodriguez
    Grupo de Mecanica Espacial, University of Zaragoza, SPAIN
    Contact: <tides@unizar.es>

Python port and subsequent modifications:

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
import warnings
from contextlib import nullcontext
from fractions import Fraction

import numpy as np

# ---------------------------------------------------------------------------
# Optional multiple-precision back-end
# ---------------------------------------------------------------------------

try:
    import gmpy2
    HAS_GMPY2 = True
except ImportError:
    # gmpy2 is optional: without it the package still works in float64 and
    # only the multiple-precision mode is disabled.
    HAS_GMPY2 = False

    class gmpy2:  # noqa: N801 - dummy stub
        """Stub so that ``isinstance(x, gmpy2.mpfr)`` is always False."""
        mpfr = type(None)


#: Accepted values of ``TidesSolver(precision=...)``.
PRECISIONS = (None, "double", "dd", "mpfr")


def resolve_precision(precision, is_mpfr=None):
    """
    Validate ``precision`` together with the older ``is_mpfr`` switch and
    return the value of the latter that applies (None: detect from the
    inputs).
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    if precision is None:
        return is_mpfr
    if is_mpfr is not None and bool(is_mpfr) != (precision == "mpfr"):
        raise ValueError(f"is_mpfr={is_mpfr} contradicts precision={precision!r}; pass only precision")
    if precision != "double" and not HAS_GMPY2:
        raise ValueError(f"precision={precision!r} requires gmpy2")
    return precision == "mpfr"


def dd_context():
    """gmpy2 context for the ``mpfr`` side of double-double work: 128 bits, or the current precision if higher."""
    context = gmpy2.get_context()
    return gmpy2.context(context, precision=max(context.precision, 128))


def state_context(*arrays):
    """
    gmpy2 context to compute with ``arrays`` (any nesting numpy accepts) at
    the precision of the ``gmpy2.mpfr`` numbers in them, or the current one
    if higher: gmpy2 rounds every operation to its context, 53 bits by
    default, whatever the precision of the operands. A context that changes
    nothing if there are none.
    """
    arrays = [array for array in map(np.asarray, arrays) if array.dtype == object] if HAS_GMPY2 else []
    precisions = [x.precision for array in arrays for x in array.flat if isinstance(x, gmpy2.mpfr)]
    if not precisions:
        return nullcontext()
    context = gmpy2.get_context()
    return gmpy2.context(context, precision=max(context.precision, *precisions))


def keep_mpfr(value):
    """``value`` if it is a ``gmpy2.mpfr``, ``to_mpfr(value)`` otherwise."""
    return value if isinstance(value, gmpy2.mpfr) else to_mpfr(value)


def to_mpfr(value):
    """Convert ``value`` to ``gmpy2.mpfr`` at the currently configured precision.

    Goes through ``str(value)`` rather than a direct ``gmpy2.mpfr(value)``
    so a plain Python float's usual decimal literal is what gets
    reinterpreted at the target precision, instead of that float's exact
    (but visually surprising) binary64 value padded with zero bits.
    ``gmpy2.get_context().precision`` controls the target precision --
    unset, that's gmpy2's own default. Used internally by ``TidesSolver``
    to convert ``v_init``/``p_init`` up to arbitrary precision when
    ``is_mpfr=True``, regardless of what dtype they were built in.
    """
    if not HAS_GMPY2:
        raise ValueError("to_mpfr requires gmpy2 to be installed")
    return gmpy2.mpfr(str(value))


def as_float64(array: np.ndarray) -> np.ndarray:
    """Cast an mpfr (``dtype=object``) array to plain ``float64``.

    ``array`` is ``dtype=object`` holding ``gmpy2.mpfr`` values when the
    system was integrated at arbitrary precision (``is_mpfr=True``). Several
    things downstream of ``exotides.nbody.unpack_state``/``compute_energy``
    can't handle that directly:

    - NumPy ufuncs (``np.sqrt``, and anything built on it like
      ``np.linalg.norm``) called on an ``object`` array look for a
      ``.sqrt()`` *method* on each element, which ``gmpy2.mpfr`` doesn't
      have (unlike the module-level ``gmpy2.sqrt(x)``), so they raise
      instead of computing anything.
    - matplotlib's 3D machinery (``mpl_toolkits.mplot3d``) calls NumPy
      ufuncs like ``np.isfinite`` directly on plotted data during
      rendering.

    None of that is precision display/analysis code could show or check
    anyway, so casting right after ``unpack_state`` -- before any further
    plain-NumPy arithmetic -- loses nothing while sidestepping all of the
    above. A no-op (returns ``array`` unchanged) when it's already a
    float dtype.
    """
    return array.astype(np.float64) if array.dtype == object else array


def vector_norm(vec, axis=-1):
    """
    Euclidean norm along ``axis``, for either plain ``float64`` or
    ``gmpy2.mpfr`` (``dtype=object``) arrays.

    ``np.linalg.norm`` calls ``np.sqrt`` internally, which -- like any
    NumPy ufunc -- looks for a ``.sqrt()`` *method* on each element when
    given an ``object``-dtype array; ``gmpy2.mpfr`` doesn't have one (only
    the module-level ``gmpy2.sqrt(x)``), so it raises instead of computing
    anything (the same issue ``as_float64`` works around for
    display/plotting code). This dispatches to an elementwise
    ``gmpy2.sqrt`` in that case instead, so quantities derived from an
    ``is_mpfr=True`` integration (e.g. body separations) can be measured
    without dropping to ``float64`` first -- unlike ``as_float64``, this
    keeps full precision, that of ``vec`` whatever the current gmpy2 context
    (``state_context``).

    Parameters
    ----------
    vec : array-like
        E.g. shape (3,) for one vector, or (steps, 3) for a trajectory of
        them (with ``axis=1``/``-1``, the default).
    axis : int, optional
        Axis to reduce over.

    Returns
    -------
    scalar or ndarray
    """
    vec = np.asarray(vec)
    is_mpfr = HAS_GMPY2 and vec.dtype == object and any(
        isinstance(x, gmpy2.mpfr) for x in vec.flat
    )
    if not is_mpfr:
        return np.linalg.norm(vec, axis=axis)

    with state_context(vec):
        sq_sum = np.sum(vec * vec, axis=axis)
        if np.ndim(sq_sum) == 0:
            return gmpy2.sqrt(sq_sum)
        return np.array([gmpy2.sqrt(x) for x in sq_sum], dtype=object)


# ---------------------------------------------------------------------------
# Type-agnostic scalar math helpers
# ---------------------------------------------------------------------------

def _exp(x):
    if HAS_GMPY2 and isinstance(x, gmpy2.mpfr):
        return gmpy2.exp(x)
    return math.exp(x)


def _log(x):
    if HAS_GMPY2 and isinstance(x, gmpy2.mpfr):
        return gmpy2.log(x)
    return math.log(x)


def _sin(x):
    if HAS_GMPY2 and isinstance(x, gmpy2.mpfr):
        return gmpy2.sin(x)
    return math.sin(x)


def _cos(x):
    if HAS_GMPY2 and isinstance(x, gmpy2.mpfr):
        return gmpy2.cos(x)
    return math.cos(x)


# ---------------------------------------------------------------------------
# Taylor series algebra functions
# ---------------------------------------------------------------------------

def mul_mc(u, v, k):
    """
    k-th Taylor coefficient of W = U * V  (discrete convolution).

    Parameters
    ----------
    u, v : array-like
        Coefficient arrays of U and V (length >= k+1).
    k : int
        Target order.

    Returns
    -------
    scalar
        The k-th coefficient of the product series.
    """
    # Product of Taylor series: coefficient k is the convolution over all
    # pairs of orders that add up to k.
    w = u[0] * v[k]
    for j in range(1, k + 1):
        w += u[j] * v[k - j]
    return w


def div_mc(u, v, w, k):
    """
    k-th Taylor coefficient of W = U / V.

    Parameters
    ----------
    u, v : array-like
        Coefficient arrays of numerator U and denominator V.
    w : array-like
        Already-computed coefficients of the quotient W (orders 0..k-1).
    k : int
        Target order.

    Returns
    -------
    scalar

    Raises
    ------
    ZeroDivisionError
        If v[0] == 0.
    """
    # Division by recurrence: the coefficients of w already computed at lower
    # orders are used to solve for the new one.
    if v[0] == 0.0:
        raise ZeroDivisionError("div_mc: denominator leading coefficient v[0] is zero")
    ww = u[k]
    for j in range(1, k + 1):
        ww -= v[j] * w[k - j]
    return ww / v[0]


def inv_mc(p, u, w, k):
    """
    k-th Taylor coefficient of W = p / U.

    Parameters
    ----------
    p : scalar
        Constant numerator.
    u : array-like
        Coefficient array of denominator U.
    w : array-like
        Already-computed coefficients of W (orders 0..k-1).
    k : int
        Target order.

    Returns
    -------
    scalar

    Raises
    ------
    ZeroDivisionError
        If u[0] == 0.
    """
    # Case p / U. Zeros are built from u so that the numeric type (float or
    # mpfr) is preserved.
    if u[0] == 0.0:
        raise ZeroDivisionError("inv_mc: denominator leading coefficient u[0] is zero")
    if k == 0:
        ww = u[0] * 0.0 + 1.0   # preserves mpfr type if needed
    else:
        ww = u[k] * 0.0          # zero with correct type
        for j in range(k):
            ww -= u[k - j] * w[j]
    ww /= u[0]
    return ww * p


def exp_mc(u, v, k):
    """
    k-th Taylor coefficient of V = exp(U).

    Parameters
    ----------
    u : array-like
        Coefficient array of U.
    v : array-like
        Already-computed coefficients of exp(U) (orders 0..k-1).
    k : int
        Target order.

    Returns
    -------
    scalar
    """
    # If V = exp(U), then V' = U' * V: this recurrence avoids symbolic
    # differentiation and uses only previous coefficients.
    if k == 0:
        return _exp(u[0])
    w = k * v[0] * u[k]
    for j in range(1, k):
        w += (k - j) * v[j] * u[k - j]
    return w / k


def pow_mc_c(u, c, w, k):
    """
    k-th Taylor coefficient of W = U^c  (c is a real constant exponent).

    Parameters
    ----------
    u : array-like
        Coefficient array of U.
    c : float
        Exponent.
    w : array-like
        Already-computed coefficients of W (orders 0..k-1).
    k : int
        Target order.

    Returns
    -------
    scalar

    Raises
    ------
    ZeroDivisionError
        If k==0 and u[0]==0.
    """
    # Power with a constant exponent: order 0 sets the initial scale and the
    # higher orders follow by recurrence.
    if k == 0:
        if u[0] == 0.0:
            raise ZeroDivisionError("pow_mc_c: u[0] is zero, cannot raise to power c")
        return u[0] ** c
    if u[0] != 0.0:
        ww = c * k * w[0] * u[k]
        for j in range(1, k):
            ww += (c * (k - j) - j) * w[j] * u[k - j]
        return ww / (k * u[0])
    return u[0] * 0.0


def log_mc(u, w, k):
    """
    k-th Taylor coefficient of W = log(U).

    Parameters
    ----------
    u : array-like
        Coefficient array of U.
    w : array-like
        Already-computed coefficients of W (orders 0..k-1).
    k : int
        Target order.

    Returns
    -------
    scalar

    Raises
    ------
    ZeroDivisionError
        If k==0 and u[0]==0.
    """
    # For W = log(U), the identity U * W' = U' gives the recurrence.
    if k == 0:
        if u[0] == 0.0:
            raise ZeroDivisionError("log_mc: u[0] is zero")
        return _log(u[0])
    ww = k * u[k]
    for j in range(1, k):
        ww -= (k - j) * u[j] * w[k - j]
    return ww / (k * u[0])


def sin_mc(u, cos_u, k):
    """
    k-th Taylor coefficient of sin(U).

    Parameters
    ----------
    u : array-like
        Coefficient array of U.
    cos_u : array-like
        Already-computed Taylor coefficients of cos(U) (orders 0..k-1).
    k : int
        Target order.

    Returns
    -------
    scalar
    """
    # sin(U) is computed together with the already available coefficients of
    # cos(U).
    if k == 0:
        return _sin(u[0])
    ww = u[1] * cos_u[k - 1]
    for j in range(2, k + 1):
        ww += j * u[j] * cos_u[k - j]
    return ww / k


def cos_mc(u, sin_u, k):
    """
    k-th Taylor coefficient of cos(U).

    Parameters
    ----------
    u : array-like
        Coefficient array of U.
    sin_u : array-like
        Already-computed Taylor coefficients of sin(U) (orders 0..k-1).
    k : int
        Target order.

    Returns
    -------
    scalar
    """
    # cos(U) is computed together with the already available coefficients of
    # sin(U).
    if k == 0:
        return _cos(u[0])
    ww = -u[1] * sin_u[k - 1]
    for j in range(2, k + 1):
        ww -= j * u[j] * sin_u[k - j]
    return ww / k


# ---------------------------------------------------------------------------
# TIDES Integrator
# ---------------------------------------------------------------------------

#: Accepted values of ``TidesSolver(order_rule=...)``.
ORDER_RULES = ("tides", "jorba-zou")

# Event detection (TidesSolver.solve): parts of a step at whose ends the event
# functions are evaluated, and the ratio of the golden-section search.
EVENT_SUBINTERVALS = 8
GOLDEN = 0.6180339887498949


def _output_times(times, tini, number):
    """The output times of ``TidesSolver.solve(times=...)`` as a list of ``number``, checked."""
    times = [number(t) for t in times]
    if not times:
        raise ValueError("times must hold at least one output time")
    path = [number(tini), *times]
    sign = 1 if times[-1] >= path[0] else -1
    if not all(sign * (b - a) >= 0 for a, b in zip(path, path[1:])):
        raise ValueError("times must be in order, all of them after tini (or all before it, to integrate backwards)")
    return times


def _derivative_weights(bits):
    """
    Weights ``c_1..c_m`` of the central difference of order 2m, ``h f'(x) =
    sum_k c_k (f(x + k h) - f(x - k h))``, with m for ``bits`` of precision
    when m h is an eighth of a Taylor step.
    """
    m = max(5, math.ceil(bits / 13))
    return [Fraction((-1) ** (k + 1) * math.factorial(m) ** 2, k * math.factorial(m - k) * math.factorial(m + k))
            for k in range(1, m + 1)]


def vector_error_groups(nvar, size=3, skip=()):
    """
    Error-control groups of consecutive ``size``-component vectors for
    ``TidesSolver(error_groups=...)``: ``[[0, 1, 2], [3, 4, 5], ...]`` for
    ``size=3``, i.e. one group per position and per velocity vector of an
    N-body state packed by ``exotides.nbody.pack_state``. ``skip`` lists
    vectors (by their index in that sequence) left out of error control,
    e.g. the barycentre of a Jacobi state (exotides/jacobi.py).
    """
    if nvar % size:
        raise ValueError(f"nvar={nvar} is not a multiple of the vector size {size}")
    skip = set(skip)
    return [list(range(size * k, size * (k + 1))) for k in range(nvar // size) if k not in skip]

class TidesSolver:
    """
    Variable-stepsize, variable-order Taylor integrator.

    Mirrors the behaviour of the TIDES C minimal integrator library.
    Supports both ``float`` (double precision) and ``gmpy2.mpfr``
    (arbitrary multiple precision), chosen by ``is_mpfr`` -- by default
    (``is_mpfr=None``) auto-detected from whether ``v_init``/``p_init``
    passed to ``solve`` already hold ``gmpy2.mpfr`` values.

    Parameters
    ----------
    mincseries_func : callable
        Function ``f(t, v, p, XVAR, ORDER, MO)`` that fills *XVAR* with
        Taylor coefficients up to *ORDER* for each state variable.
    nvar : int
        Number of state variables.
    npar : int
        Number of parameters.
    tolrel : float or mpfr
        Relative tolerance.
    tolabs : float or mpfr
        Absolute tolerance.
    maxord : int
        Maximum Taylor order allowed.
    minord : int
        Minimum Taylor order allowed.
    nordinc : int
        Extra order increment added on top of the tolerance-derived estimate
        of ``order_rule="tides"`` (unused by ``"jorba-zou"``).
    order_rule : {"jorba-zou", "tides"}
        How the Taylor order follows from the effective tolerance ``tol``
        (then clamped to ``[minord, maxord]``). ``"jorba-zou"`` (default) is
        the optimal order of Jorba & Zou (2005, Exp. Math. 14, 99),
        ``ceil(-ln(tol)/2 + 1)``, which minimises the work per unit time
        when computing the coefficients costs ~order^2: 15 at 1e-12 and 20
        at 1e-16. ``"tides"`` is the C TIDES rule,
        ``floor(-log10(tol)/2) + nordinc``: 11 and 13 there. With
        ``"jorba-zou"`` the steps are 2-3 times longer; the step-size
        formula is the same, so the error per step is
        closer to the tolerance (up to ~10x larger global error than
        ``"tides"`` at the same tolerance around 1e-10), but for the same
        error it takes less time (1.6-2.6x less with the Numba N-body core
        on a Kepler orbit and a star-planet-moon triple, from 1e-8 to 1e-16).
    error_groups : sequence of index sequences, optional
        Error control by groups of state variables (0-based indices into the
        state vector). ``None`` (default) is the C TIDES behaviour: one
        infinity norm over the whole state, so the tolerance
        ``tolabs + tolrel * max|y|`` is set by the largest variable. With
        groups, each group gets its own tolerance
        ``tolabs + tolrel * max_{i in group}|y_i|`` and proposes its own
        step from its own coefficients; the smallest step is taken and the
        order follows the most demanding group. One group per position and
        velocity vector (``vector_error_groups``) gives every vector
        relative accuracy on its own scale -- the point of integrating a
        hierarchy in Jacobi coordinates (exotides/jacobi.py), where a tight
        inner orbit is a small vector of its own instead of the difference
        of two large barycentric ones. Variables in no group are not
        error-controlled. A group whose coefficients all vanish does not
        limit the step; keep ``tolabs > 0`` if a group's variables can all
        be zero while their derivatives are not.
    compensated_summation : bool
        Add each step's increment to the state with compensated (Kahan)
        summation, as the time is already advanced (default ``True``). The
        increment is small next to the state, so plain addition loses its
        low bits at every step and the rounding errors accumulate with a
        bias; the compensation keeps them and feeds them into the next step.
        ``False`` restores plain addition (to measure the difference).
    defect_error_control : bool
        Whether to apply defect-error-control step rejection (DEC).
    stepsize_controller : {"pytides", "original"}
        Which stepsize-estimate formula ``get_step`` uses, both sharing the
        same last-nonzero-coefficient search, [rmin, rmax]-relative
        clamping, and safety factor. ``"original"`` (default) reproduces
        Abad et al. (2012, Algorithm 924)'s own same-index pairing, where a
        term at order k contributes ``(TOL/|y^[k]|)^(1/k)``. ``"pytides"``
        is the variant previously shipped as the default: each retained
        coefficient at order k is instead paired with the tolerance
        exponent of the *next*, untruncated order (see the comment in
        ``get_step`` below). Written as ``(TOL_eff/|y^[q]|)^(1/q)``, that
        estimate is the "original" one at an order-dependent, looser
        effective tolerance ``TOL_eff = TOL^(q/(q+1))``: at the same
        requested ``tolrel``/``tolabs`` it takes ~20% fewer coefficient
        evaluations and returns ~10x larger errors, while both controllers
        lie on the same cost-vs-error curve (work-precision sweep on a
        Kepler orbit and a hierarchical triple). It is therefore an
        alternative, not an improvement, and it does not honour the
        requested tolerance as literally as "original" -- which is why it
        stopped being the default after it produced a spurious instability
        in long integrations of hierarchical systems with a short inner
        period. To trade accuracy for speed, prefer a looser tolerance with
        "original".
    is_mpfr : bool or None
        Selects the integration precision, independently of how
        ``v_init``/``p_init`` were built (``exotides.orbital.
        HierarchicalSystem`` and ``exotides.nbody.pack_state`` build plain
        ``float64`` unless they are given ``gmpy2.mpfr`` inputs -- ``G``,
        masses and elements, or positions and velocities, respectively).
        ``None`` (default) auto-detects from whether ``v_init``/``p_init``
        passed to ``solve`` already hold ``gmpy2.mpfr`` values.
        ``True``/``False`` forces
        ``solve`` to convert them to that precision up front (via
        ``exotides.core.to_mpfr`` or plain ``float``, respectively) instead
        of trusting their existing dtype -- e.g. run a plain-``float64``-built
        system through an arbitrary-precision integration, without having
        to build the initial conditions in ``gmpy2.mpfr`` at all.
    precision : {None, "double", "dd", "mpfr"}
        The same choice by name: ``"double"`` is ``is_mpfr=False``,
        ``"mpfr"`` is ``is_mpfr=True`` and ``None`` (default) leaves it to
        ``is_mpfr``. ``"dd"`` is double-double arithmetic, ~32 digits
        (exotides/integrators/doubledouble.py): the coefficients are compiled
        with Numba and everything else works as in the other precisions,
        events included. It needs Numba, gmpy2 and equations it can trace
        (``make_mincseries``, ``make_nbody_mincseries``,
        ``nbody_mincseries``...), and has no ``defect_error_control``; times,
        states and event data come back as 128-bit ``gmpy2.mpfr``, and event
        functions receive them so. Choose tolerances to match (1e-30, with
        ``maxord`` >= 36).
    """

    def __init__(
        self,
        mincseries_func,
        nvar,
        npar,
        tolrel=1e-16,
        tolabs=1e-16,
        maxord=40,
        minord=6,
        nordinc=5,
        defect_error_control=False,
        stepsize_controller="original",
        is_mpfr=None,
        order_rule="jorba-zou",
        error_groups=None,
        compensated_summation=True,
        precision=None,
    ):
        resolve_precision(precision, is_mpfr)
        if is_mpfr and not HAS_GMPY2:
            raise ValueError("is_mpfr=True requires gmpy2 to be installed")
        if stepsize_controller not in ("pytides", "original"):
            raise ValueError(
                f"stepsize_controller must be 'pytides' or 'original', got {stepsize_controller!r}"
            )
        if order_rule not in ORDER_RULES:
            raise ValueError(f"order_rule must be one of {ORDER_RULES}, got {order_rule!r}")
        self.mincseries = mincseries_func
        self.nvar = nvar
        self.npar = npar
        self.tolrel = tolrel
        self.tolabs = tolabs
        self.maxord = maxord
        self.minord = minord
        self.nordinc = nordinc
        self.defect_error_control = defect_error_control
        self.stepsize_controller = stepsize_controller
        self.is_mpfr = is_mpfr
        self.precision = precision
        self.order_rule = order_rule
        self.error_groups = error_groups
        self.compensated_summation = compensated_summation
        self.last_events = []
        self.last_run_stats = {}

    # ------------------------------------------------------------------
    # Order and error-control helpers
    # ------------------------------------------------------------------

    def _order_for(self, tolo, is_mpfr=False):
        """
        Taylor order for the effective tolerance ``tolo`` (see
        ``order_rule``), clamped to ``[minord, maxord]``.
        """
        if self.order_rule == "tides":
            log10_tol = float(gmpy2.log10(tolo)) if is_mpfr else math.log10(float(tolo))
            order = math.floor(-log10_tol / 2) + self.nordinc
        else:  # "jorba-zou"
            log_tol = float(gmpy2.log(tolo)) if is_mpfr else math.log(float(tolo))
            order = math.ceil(-0.5 * log_tol + 1.0)
        return max(self.minord, min(self.maxord, order))

    def _error_groups(self):
        """
        Validated ``error_groups`` as a list of integer index arrays, or
        ``None`` for the default single group of all variables.
        """
        if self.error_groups is None:
            return None
        groups = []
        for group in self.error_groups:
            idx = np.asarray(group, dtype=np.intp).ravel()
            if idx.size == 0:
                raise ValueError("error_groups: every group needs at least one variable index")
            if idx.min() < 0 or idx.max() >= self.nvar:
                raise ValueError(f"error_groups: indices must lie in [0, {self.nvar}), got {group!r}")
            groups.append(idx)
        if not groups:
            raise ValueError("error_groups must hold at least one group (or be None)")
        return groups

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def solve(self, v_init, p_init, tini, tend=None, dt=None, events=None, times=None):
        """
        Integrate the system from *tini* to *tend*, recording state at
        multiples of *dt*, or at given *times*.

        Parameters
        ----------
        v_init : array-like
            Initial state vector (length ``nvar``).
        p_init : array-like
            Parameter vector (length ``npar``).
        tini, tend, dt : float or mpfr
            Start time, end time, output step size.
        times : sequence of float or mpfr, optional
            Output times, instead of *tend* and *dt*: any times from *tini*
            on, in order (all forwards or all backwards; repeated ones are
            allowed), as in the C TIDES library's ``dp_tides_list``. The
            integration ends at the last one and the states returned are
            those at these times only, so *tini* is included only if it is
            one of them. They do not affect the steps: each state is read
            from the Taylor polynomial of the step that contains it.
        events : sequence of exotides.events.Event, optional
            Zero-crossing events to watch for during integration (see
            ``exotides/events.py``). Within each accepted adaptive step, every
            event's scalar function is evaluated at the step's endpoints
            and at evenly spaced points inside it, using the same dense
            Taylor polynomial (``horner``) already computed for that step
            -- the mechanism of the original C TIDES library's
            ``dp_tides_find_zeros`` -- and any sign change is bisected
            (cheap: more ``horner`` evaluations, no re-integration) to
            locate the crossing time precisely. Where the function comes
            close to zero between two points without changing sign, its
            extremum is searched for, so that a pair of close crossings
            (a grazing collision) is found too. Events of kind
            ``"minimum"``, ``"maximum"`` or ``"extremum"`` do the same with
            the derivative of the function along the solution, obtained by
            high-order central differences on the same polynomial.
            Triggered events are recorded in
            ``self.last_events`` (cleared at the start of every call). If
            the earliest crossing within a step belongs to a ``terminal``
            event, integration stops exactly there instead of continuing
            to *tend*.

        Returns
        -------
        t_hist : ndarray
            1-D array of recorded times.
        v_hist : ndarray
            2-D array of shape ``(len(t_hist), nvar)`` with states.

        Also sets ``self.last_run_stats`` (cleared/overwritten at the start
        of every call, same lifetime as ``self.last_events``):
        ``{"accepted_steps", "rejected_steps", "mean_order",
        "coefficient_evals"}`` -- ``coefficient_evals`` sums ``order + 1``
        over every accepted step, a proxy for total recurrence/RHS cost
        (cheap steps at low order cost less than expensive ones at high
        order, unlike a plain step count). Useful for comparing
        ``stepsize_controller`` variants on the same problem.

        Raises ``FloatingPointError`` if the state stops being finite (a
        collision or another singularity of the equations).
        """
        if times is None:
            if tend is None or dt is None:
                raise TypeError("solve() needs tend and dt, or times")
        elif tend is not None or dt is not None:
            raise TypeError("solve() takes either tend and dt or times, not both")
        if self.precision == "dd":
            resolve_precision(self.precision, self.is_mpfr)
            with dd_context():
                return self._solve(v_init, p_init, tini, tend, dt, events, times)
        return self._solve(v_init, p_init, tini, tend, dt, events, times)

    def _solve(self, v_init, p_init, tini, tend, dt, events, times):
        self.last_events = []
        self.last_run_stats = {}
        is_dd = self.precision == "dd"
        requested = resolve_precision(self.precision, self.is_mpfr)
        if requested is None:
            # Decide whether to work in multiple precision: a single mpfr
            # variable or parameter is enough to keep that type throughout
            # the computation.
            is_mpfr = HAS_GMPY2 and (
                any(isinstance(x, gmpy2.mpfr) for x in v_init)
                or any(isinstance(x, gmpy2.mpfr) for x in p_init)
            )
        else:
            # Explicit choice (constructor is_mpfr=True/False): honoured
            # regardless of the actual dtype of v_init/p_init.
            is_mpfr = requested

        dtype = object if is_mpfr else np.float64

        if is_dd:
            if self.defect_error_control:
                raise ValueError("precision='dd' does not support defect_error_control")
            # State arrays have shape (2, nvar), high and low parts.
            from .integrators.doubledouble import DoubleDoubleSeries
            series_dd = DoubleDoubleSeries(self.mincseries, p_init, self.nvar, self.npar, self.maxord)
            v = series_dd.state(v_init)
        elif is_mpfr:
            v = np.array([to_mpfr(x) for x in v_init], dtype=dtype)
            p = np.array([to_mpfr(x) for x in p_init], dtype=dtype)
        else:
            v = np.array(v_init, dtype=dtype)
            p = np.array(p_init, dtype=dtype)

        t0 = tini
        tzero = tini
        deltat = dt
        if times is not None:
            times = _output_times(times, tini, gmpy2.mpfr if is_mpfr or is_dd else float)
            tend = times[-1]

        if is_mpfr or is_dd:
            t0       = gmpy2.mpfr(t0)
            tzero    = gmpy2.mpfr(tzero)
            deltat   = None if deltat is None else gmpy2.mpfr(deltat)
        if is_mpfr:
            tolabs_v = gmpy2.mpfr(self.tolabs)
            tolrel_v = gmpy2.mpfr(self.tolrel)
            extra    = gmpy2.mpfr("0.0")
            fac1     = gmpy2.mpfr("0.95")
            fac2     = gmpy2.mpfr("10.0")
            fac3     = gmpy2.mpfr("0.8")
            rmaxstep = gmpy2.mpfr("100.0")
            rminstep = gmpy2.mpfr("0.01")
        else:
            tolabs_v = float(self.tolabs)
            tolrel_v = float(self.tolrel)
            extra    = 0.0
            fac1     = 0.95
            fac2     = 10.0
            fac3     = 0.8
            rmaxstep = 100.0
            rminstep = 0.01
        if is_dd:
            # The time and the steps are mpfr from the first one, event offsets included.
            extra = gmpy2.mpfr(0)

        # Integration direction: the same solver can go forward or backward
        # in time.
        tflag = 0 if t0 < tend else 1
        if times is None and (deltat < 0) != (tflag == 1):
            deltat = -deltat

        # Output history, and the index of the next output time. The initial
        # point is always stored on a grid of step dt; with a list of times,
        # only if it is one of them.
        ipos = 1 if times is None else sum(1 for ti in times if ti == t0)
        t_hist = [t0] * ipos
        v_hist = [v.copy() for _ in range(ipos)]

        def output_time(i):
            # The i-th output time, or None after the last one of the list.
            if times is None:
                return tzero + i * deltat
            return times[i] if i < len(times) else None

        # XVAR holds the Taylor coefficients of time and of the state
        # variables; XVAR2 is reserved for the optional defect control.
        if is_mpfr:
            XVAR = np.empty((self.maxord + 1, self.nvar + 1), dtype=object)
            XVAR.fill(gmpy2.mpfr("0.0"))
            XVAR2 = np.empty((2, self.nvar + 1), dtype=object)
            XVAR2.fill(gmpy2.mpfr("0.0"))
        else:
            XVAR  = np.zeros((self.maxord + 1, self.nvar + 1), dtype=np.float64)
            XVAR2 = np.zeros((2, self.nvar + 1), dtype=np.float64)

        # Coefficients of the state variables alone, for the norms.
        coefficients = series_dd.hi if is_dd else XVAR[:, 1:]

        # Compensation term of the state's compensated summation (see
        # advance_state below): the true state is v + v_comp.
        if is_mpfr:
            v_comp = np.empty(self.nvar, dtype=object)
            v_comp.fill(gmpy2.mpfr("0.0"))
        else:
            v_comp = np.zeros(self.nvar, dtype=np.float64)

        accepted_steps = 0
        rejected_steps = 0
        order_sum = 0
        coefficient_evals = 0

        # Error-control groups (see the error_groups parameter): None means
        # one group holding every state variable, the C TIDES behaviour.
        groups = self._error_groups()
        n_groups = 1 if groups is None else len(groups)
        if groups is not None:
            # Every group's indices, padded with the index of a zero appended
            # to the absolute values, so that the norms of all the groups
            # come from one reduction (group_maxima) instead of one per group.
            group_index = np.full((n_groups, max(len(g) for g in groups)), self.nvar, dtype=np.int64)
            for row, g in enumerate(groups):
                group_index[row, :len(g)] = g
            padded = None if is_mpfr else np.zeros(self.nvar + 1, dtype=np.float64)
            padded_rows = None if is_mpfr else np.zeros((self.maxord + 1, self.nvar + 1), dtype=np.float64)

        zero_v  = gmpy2.mpfr("0.0") if is_mpfr else 0.0
        ynb     = [zero_v] * n_groups
        stepant = zero_v
        nitermax = 5
        zero_series_warned = False  # see get_step: warn once per solve()

        # ---- inner helpers ------------------------------------------------

        def group_maxima(absvec):
            # Largest entry of every error-control group of absvec.
            if groups is None:
                return [np.max(absvec)]
            if padded is None:
                return np.append(absvec, zero_v)[group_index].max(axis=1)
            padded[:-1] = absvec
            return padded[group_index].max(axis=1)

        def group_norms(vec):
            # Infinity norm of every error-control group of a state vector.
            norms = group_maxima(np.abs(vec))
            return norms if groups is None else norms.tolist()

        def coefficient_norms(order):
            # Infinity norms of the order-0..order Taylor coefficients of
            # every error-control group, table[k, g], from one reduction
            # (the step rule may scan every order of a group whose
            # high-order coefficients vanish).
            rows = np.abs(coefficients[:order + 1])
            if groups is None:
                return rows.max(axis=1)[:, np.newaxis]
            if padded_rows is None:
                zeros = np.empty((order + 1, 1), dtype=object)
                zeros.fill(zero_v)
                rows = np.concatenate((rows, zeros), axis=1)
            else:
                padded_rows[:order + 1, :-1] = rows
                rows = padded_rows[:order + 1]
            return rows[:, group_index].max(axis=2)

        def get_tolerances(ynb_vals):
            # Set the tolerance and Taylor order from the size of the
            # solution, reproducing the heuristic of the C TIDES integrator,
            # once per error-control group: each group gets its own
            # tolerance, and the order follows the most demanding one.
            yna = group_norms(v[0] if is_dd else v)
            tols = []
            tolo = None
            for yna_g, ynb_g in zip(yna, ynb_vals):
                tols.append(tolabs_v + max(yna_g, ynb_g) * tolrel_v)
                miny = min(yna_g, ynb_g)
                if miny > 0.0:
                    tolo_g = min(tolabs_v / miny, tolrel_v)
                else:
                    tolo_g = min(tolabs_v, tolrel_v)
                tolo = tolo_g if tolo is None else min(tolo, tolo_g)
            order = self._order_for(tolo, is_mpfr)
            return tols, tolo, order, yna

        def get_step(order, tols, stepant_val):
            # Estimate the step from the last nonzero coefficients: if the
            # high-order terms are small, a longer step can be taken without
            # losing accuracy. With several error-control groups, each one
            # proposes a step from its own coefficients and tolerance and the
            # smallest is taken.
            nonlocal zero_series_warned
            table = coefficient_norms(order)

            step_val = None
            for g_idx, tol in enumerate(tols):
                step_g = group_step(order, tol, table[:, g_idx])
                if step_g is not None and (step_val is None or step_g < step_val):
                    step_val = step_g
            if step_val is None:
                # Every derivative coefficient is zero. For an autonomous
                # system this is an equilibrium, where y(t) = y0 is the exact
                # solution for all t, but the step formula below has no
                # coefficient to work with (it would give an infinite step).
                # Step to the next output point and re-evaluate there: exact
                # at an equilibrium, and still safe for a non-autonomous
                # right-hand side whose coefficients vanish only momentarily.
                if not zero_series_warned:
                    zero_series_warned = True
                    warnings.warn(
                        f"All Taylor coefficients of order >= 1 are zero at t = {float(t0):g}: the "
                        "state is an equilibrium (if the system is autonomous) and is kept "
                        "constant, stepping from one output point to the next. Reported once "
                        "per integration.",
                        RuntimeWarning,
                        stacklevel=4,
                    )
                return output_time(ipos) - t0

            if stepant_val != 0.0:
                rstep = step_val / stepant_val
                if rstep > rmaxstep:
                    step_val = rmaxstep * stepant_val
                elif rstep < rminstep:
                    step_val = rminstep * stepant_val

            step_val *= fac1
            if tflag == 1:
                step_val = -step_val
            return step_val

        def group_step(order, tol, coef_norm):
            # Step proposed by one error-control group, from the norms
            # coef_norm[k] of its order-k coefficients; None when all of
            # them vanish (nothing in the group limits the step).
            ord_val = order + 1
            ynu = zero_v
            while ord_val > 0:
                ord_val -= 1
                ynu = coef_norm[ord_val]
                if ynu != 0.0:
                    break
            if ord_val == 0:
                return None
            orda  = ord_val - 1
            ordp  = ord_val + 1
            dord  = 1.0 / ord_val
            dorda = 1.0 / orda if orda > 0 else 0.0
            dordp = 1.0 / ordp

            ynp = coef_norm[orda] if orda >= 0 else zero_v
            if self.stepsize_controller == "original":
                # Abad et al. (2012, Algorithm 924)'s own ĥ_i: each retained
                # coefficient at order k is paired with *its own* exponent
                # 1/k on both TOL and ‖y^[k]‖ -- h_k = (TOL/‖y^[k]‖)^(1/k).
                if ynp == 0.0:
                    step_val = (tol ** dord) * ((1.0 / ynu) ** dord)
                else:
                    tp       = (tol ** dorda) * ((1.0 / ynp) ** dorda)
                    tu       = (tol ** dord)  * ((1.0 / ynu) ** dord)
                    step_val = min(tp, tu)
            else:
                # tp/tu pair each retained coefficient (orda=q-1, ord_val=q)
                # with the TOL exponent of the *next* term (ord_val, ordp)
                # -- i.e. each coefficient is treated as an estimator of the
                # term that is actually being truncated, not of its own
                # order. This differs from the same-index pairing above
                # ("original") -- equivalent to it at the looser effective
                # tolerance TOL^(q/(q+1)) (resp. TOL^((q-1)/q) for tp); see
                # the stepsize_controller docstring above.
                if ynp == 0.0:
                    step_val = (tol ** dordp) * ((1.0 / ynu) ** dord)
                else:
                    tp       = (tol ** dord)  * ((1.0 / ynp) ** dorda)
                    tu       = (tol ** dordp) * ((1.0 / ynu) ** dord)
                    step_val = min(tp, tu)
            return step_val

        def make_zero_vector():
            if is_mpfr:
                res = np.empty(self.nvar, dtype=object)
                res.fill(gmpy2.mpfr("0.0"))
                return res
            return np.zeros(self.nvar, dtype=np.float64)

        def horner_increment(t_val, order):
            # Taylor polynomial minus its constant term, sum_{k>=1} c_k t^k,
            # by Horner's rule (no explicit powers), for all variables at
            # once: the loop runs over orders and each operation acts on the
            # whole row, in the same order per variable as a scalar Horner.
            # With a column of offsets, one row per offset.
            temp = XVAR[order, 1:] * t_val
            for i in range(order - 1, 0, -1):
                temp = t_val * (temp + XVAR[i, 1:])
            return temp

        def horner(t_val, order):
            # Full Taylor polynomial (dense output inside the current step).
            # The compensation term of the state (see advance_state) is
            # added to the increment before the order-0 term.
            if is_dd:
                return series_dd.evaluate(t_val, order)
            return XVAR[0, 1:] + (horner_increment(t_val, order) + v_comp)

        def advance_state(t_val, order, increment=None):
            # New state at offset t_val with compensated (Kahan) summation:
            # the increment is small next to the state, so most of its low
            # bits would be lost in v + increment at every step and the
            # rounding errors would accumulate with a systematic drift.
            # v_comp keeps what was lost and feeds it into the next update,
            # as `extra` already does for the time. ``increment`` is
            # horner_increment(t_val, order) when already computed.
            if is_dd:
                return horner(t_val, order), v_comp     # 106 bits: no compensation
            if increment is None:
                increment = horner_increment(t_val, order)
            y = increment + v_comp
            new_v = v + y
            if not self.compensated_summation:
                return new_v, v_comp  # v_comp stays zero
            new_comp = (v - new_v) + y
            return new_v, new_comp

        def hornerd(t_val, order):
            # Same evaluation as horner(), applied to the derivative.
            res = make_zero_vector()
            for j in range(1, self.nvar + 1):
                temp = order * XVAR[order, j] * t_val
                for i in range(order - 1, 1, -1):
                    temp = t_val * (temp + i * XVAR[i, j])
                res[j - 1] = temp + XVAR[1, j]
            return res

        def steps_DEC(t_val, tol, order, step_val):
            # Optional defect control: compare the derivative of the
            # polynomial with the recomputed dynamics and shorten the step if
            # needed.
            nonlocal rejected_steps
            iter_count = 1
            norma = 1e99
            t_curr = step_val
            while norma > fac2 * tol and iter_count < nitermax:
                vh  = horner(t_curr, order)
                vdh = hornerd(t_curr, order)
                self.mincseries(t_val + t_curr, vh, p, XVAR2, 1, 1)
                norma = abs(XVAR2[1, 1] - vdh[0])
                for idx in range(2, self.nvar + 1):
                    norma = max(abs(XVAR2[1, idx] - vdh[idx - 1]), norma)
                if iter_count > 1:
                    t_curr = fac3 * t_curr
                    rejected_steps += 1
                iter_count += 1
            return t_curr

        # Event times: to 1e-13 in float64, to the working precision otherwise.
        event_bits = 106 if is_dd else (gmpy2.get_context().precision if is_mpfr else 53)
        event_tolerance = 1e-13 if event_bits <= 53 else 2.0 ** (4 - event_bits)
        event_bisections = 60 if event_bits <= 53 else event_bits + 10

        # Last nonzero value (absolute time, value) of what each event watches.
        # It starts the search in the next step, so that a crossing exactly
        # at the end of a step is neither missed nor counted twice.
        last_points = {}
        if events and any(evt.kind != "zero" for evt in events):
            weights = [gmpy2.mpfr(gmpy2.mpq(c)) if event_bits > 53 else float(c) for c in _derivative_weights(event_bits)]
            m_diff = len(weights)
            weight_sum = 2.0 * sum(abs(float(c)) for c in weights)
            alternating = [(-1) ** k * math.comb(2 * m_diff, k) for k in range(2 * m_diff + 1)]
            alternating_norm = math.sqrt(math.comb(4 * m_diff, 2 * m_diff))

        def event_state(state):
            # What event functions and last_events receive.
            return series_dd.to_mpfr(state) if is_dd else state

        def state_at(t_val, order):
            return event_state(horner(t_val, order))

        def states_at(offsets, order):
            if is_dd:
                return [state_at(offset, order) for offset in offsets]
            return horner(np.array(offsets, dtype=dtype)[:, np.newaxis], order)

        def slopes(evt, t_start, nstep, order, first, count):
            # Derivative of an event's function along the integration (up to
            # a positive factor) at ``count`` points an EVENT_SUBINTERVALS-th
            # of the step apart from the offset ``first``, by central
            # differences on a finer grid that they share. Values that are
            # only round-off (at an extremum) are returned as zero: the noise
            # of the function is estimated from its highest difference,
            # which vanishes for a smooth one.
            h = nstep / (EVENT_SUBINTERVALS * m_diff)
            offsets = [first + j * h for j in range(-m_diff, count * m_diff + 1)]
            f = [evt.function(t_start + offset, state) for offset, state in zip(offsets, states_at(offsets, order))]
            result = []
            for i in range(count):
                window = f[i * m_diff:(i + 2) * m_diff + 1]
                slope = sum(c * (window[m_diff + k] - window[m_diff - k]) for k, c in enumerate(weights, start=1))
                noise = max(2.0 ** (2 - event_bits) * max(abs(float(x)) for x in window),
                            10.0 * abs(float(sum(a * x for a, x in zip(alternating, window)))) / alternating_norm)
                result.append(slope if abs(slope) > weight_sum * noise else 0.0 * slope)
            return result

        def dip_offset(value, lo, hi, f_lo):
            # Golden-section search, between two offsets where an event's
            # function has the sign of f_lo, for a point where it has the
            # opposite one: (offset, value) as soon as one is found, or None
            # if its extremum towards zero does not cross it.
            sign = 1.0 if f_lo > 0.0 else -1.0
            width = abs(float(hi) - float(lo))
            x1, x2 = hi - GOLDEN * (hi - lo), lo + GOLDEN * (hi - lo)
            f1, f2 = sign * value(x1), sign * value(x2)
            while True:
                if f1 < 0.0:
                    return x1, sign * f1
                if f2 < 0.0:
                    return x2, sign * f2
                # The function is flat at its extremum: narrower intervals
                # than this no longer change its value.
                if abs(float(hi) - float(lo)) < 1e-8 * width:
                    return None
                if f1 < f2:
                    hi, x2, f2 = x2, x1, f1
                    x1 = hi - GOLDEN * (hi - lo)
                    f1 = sign * value(x1)
                else:
                    lo, x1, f1 = x1, x2, f2
                    x2 = lo + GOLDEN * (hi - lo)
                    f2 = sign * value(x2)

        def find_event_crossings(t_start, v_start, nstep, order):
            # Look for zero crossings of every event within the current
            # accepted step, of its function or, for the extrema, of the
            # derivative of its function. It is evaluated at the ends of
            # EVENT_SUBINTERVALS equal parts of the step (with the Taylor
            # polynomial already computed for it) and every sign change is
            # refined by bisection. A part without a sign change can still
            # hold two crossings (a grazing collision): where the curvature
            # of the samples allows the function to reach zero, its extremum
            # is searched for (dip_offset) and splits the part in two (not for
            # the extrema: two of them that close are not resolved).
            # Returns
            # (terminal_offset_or_None, list of (offset, state, event, kind)
            # sorted by increasing offset, increment over the whole step),
            # the increment being reused to advance the state.
            offsets = [nstep * i / EVENT_SUBINTERVALS for i in range(EVENT_SUBINTERVALS)] + [nstep]
            if is_dd:
                increment = None
                samples = [event_state(v_start), *(state_at(offset, order) for offset in offsets[1:])]
            else:
                increment = horner_increment(nstep, order)
                v_end = XVAR[0, 1:] + (increment + v_comp)
                # All the interior points at once: one column of offsets.
                inner = np.array(offsets[1:-1], dtype=dtype)[:, np.newaxis]
                samples = [v_start, *horner(inner, order), v_end]
            found = []
            for index, evt in enumerate(events):
                if evt.kind == "zero":
                    direction = evt.direction

                    def value(offset, evt=evt):
                        return evt.function(t_start + offset, state_at(offset, order))

                    f = [evt.function(t_start + offset, state) for offset, state in zip(offsets, samples)]
                else:
                    direction = {"minimum": 1, "maximum": -1, "extremum": 0}[evt.kind]

                    def value(offset, evt=evt):
                        return slopes(evt, t_start, nstep, order, offset, 1)[0]

                    f = slopes(evt, t_start, nstep, order, offsets[0], len(offsets))
                bend = max(abs(f[i - 1] - 2 * f[i] + f[i + 1]) for i in range(1, EVENT_SUBINTERVALS))
                # Points with a definite sign, dips included, from the last one
                # of the previous step. An event that is exactly zero at the
                # start of the integration does not fire there.
                points = []
                if index in last_points:
                    t_last, f_last = last_points[index]
                    points.append((t_last - t_start, f_last))
                for i, (offset, fi) in enumerate(zip(offsets, f)):
                    if evt.kind == "zero" and i > 0 and f[i - 1] * fi > 0.0 and min(abs(f[i - 1]), abs(fi)) <= bend:
                        dip = dip_offset(value, offsets[i - 1], offset, f[i - 1])
                        if dip is not None:
                            points.append(dip)
                    if fi != 0.0 and (i > 0 or not points):
                        points.append((offset, fi))
                if points:
                    last_points[index] = (t_start + points[-1][0], points[-1][1])

                for (lo, flo), (hi, fhi) in zip(points, points[1:]):
                    if (flo < 0.0) == (fhi < 0.0):
                        continue
                    if direction != 0 and (direction > 0) != (fhi > 0.0):
                        continue
                    kind = "zero" if evt.kind == "zero" else ("minimum" if fhi > 0.0 else "maximum")
                    for _ in range(event_bisections):
                        mid = 0.5 * (lo + hi)
                        fmid = value(mid)
                        if (fmid < 0.0) == (flo < 0.0):
                            lo, flo = mid, fmid
                        else:
                            hi = mid
                        if abs(float(hi - lo)) < event_tolerance * max(1.0, abs(float(nstep))):
                            break
                    offset = 0.5 * (lo + hi)
                    found.append((offset, state_at(offset, order), evt, kind))

            found.sort(key=lambda item: item[0] if nstep >= 0 else -item[0])

            terminal_offset = None
            kept = []
            for hit in found:
                offset, _, evt, _ = hit
                kept.append(hit)
                if evt.terminal:
                    terminal_offset = offset
                    break
            return terminal_offset, kept, increment

        # ---- main integration loop ----------------------------------------

        while ((t0 < tend) and (tflag == 0)) or ((t0 > tend) and (tflag == 1)):
            # Each pass builds a series around t0, selects an adaptive step
            # and records the output points that fall inside it.
            tols, tolo, order, yna = get_tolerances(ynb)

            if is_dd:
                series_dd.expand(t0, v, order)
            else:
                self.mincseries(t0, v, p, XVAR, order, self.maxord)

            step = get_step(order, tols, stepant)

            if self.defect_error_control:
                step = steps_DEC(t0, min(tols), order, step)

            temp  = t0
            nstep = step + extra
            t0    = temp + nstep
            extra = (temp - t0) + nstep

            # Truncate to tend if overshooting
            if ((t0 > tend) and (tflag == 0)) or ((t0 < tend) and (tflag == 1)):
                nstep = tend - temp
                t0    = tend

            accepted_steps += 1
            order_sum += order
            coefficient_evals += order + 1

            terminal_offset = None
            increment = None
            if events:
                terminal_offset, event_hits, increment = find_event_crossings(temp, v, nstep, order)
                for offset, state, evt, kind in event_hits:
                    self.last_events.append({
                        "time": temp + offset, "state": state.copy(),
                        "name": evt.name, "terminal": evt.terminal,
                        "kind": kind, "value": evt.function(temp + offset, state),
                    })

            # If a terminal event falls within this step, the effective step
            # (for recording output points and advancing the state) is cut
            # exactly at that instant.
            step_limit = nstep if terminal_offset is None else terminal_offset

            # Record the output points within the current adaptive step, even
            # though the internal step does not coincide with dt.
            while (ti := output_time(ipos)) is not None:
                tit = ti - temp
                if (tit > step_limit) if tflag == 0 else (tit < step_limit):
                    break
                t_hist.append(ti)
                v_hist.append(horner(tit, order))
                ipos += 1

            if terminal_offset is not None:
                t0 = temp + terminal_offset
                v, v_comp = advance_state(terminal_offset, order)
                if len(t_hist) == 0 or t_hist[-1] != t0:
                    t_hist.append(t0)
                    v_hist.append(v.copy())
                ynb     = yna
                stepant = abs(terminal_offset)
                stopped_by_event = True
                break

            # Advance the state to the end of the accepted step. An infinite
            # one is reported just below, not by numpy's warnings.
            with np.errstate(over="ignore", invalid="ignore"):
                v, v_comp = advance_state(nstep, order, increment)
            if not (all(map(gmpy2.is_finite, v)) if is_mpfr else np.isfinite(v).all()):
                raise FloatingPointError(
                    f"the state is no longer finite after the step from t = {float(temp)!r}: the solution "
                    "probably reaches a singularity there (two bodies colliding, in an N-body problem). "
                    "A terminal event such as exotides.events.collision_event stops before it."
                )
            ynb     = yna
            stepant = abs(nstep)
        else:
            stopped_by_event = False

        # Make sure the final point appears in the history even if round-off
        # keeps it off the output grid (unless a terminal event stopped the
        # integration before tend).
        if times is not None and not stopped_by_event:
            t_hist += times[ipos:]
            v_hist += [v.copy() for _ in times[ipos:]]
        elif not stopped_by_event and abs(float(t_hist[-1]) - float(tend)) > 1e-12:
            t_hist.append(t0)
            v_hist.append(v.copy())

        self.last_run_stats = {
            "accepted_steps": accepted_steps,
            "rejected_steps": rejected_steps,
            "mean_order": (order_sum / accepted_steps) if accepted_steps else 0.0,
            "coefficient_evals": coefficient_evals,
        }

        if is_dd:
            return np.array(t_hist, dtype=object), series_dd.to_mpfr(np.array(v_hist))
        return np.array(t_hist, dtype=dtype), np.array(v_hist, dtype=dtype)
