"""
exotides/analysis/variational.py

Variational equations and chaos indicators (MEGNO, FLI, Lyapunov exponents)
for any right-hand side that exotides.generic.make_mincseries can trace.

Variational equations
---------------------
For dy/dt = f(t, y, p), a tangent vector evolves as d(delta)/dt = J delta
with J = df/dy. J is never written down: the right-hand side is traced with
values that carry their derivatives along every tangent vector (forward-mode
automatic differentiation, exotides/analysis/_autodiff.py), so the tape
records f and J delta together and the Taylor recurrences of both come out
of the same generator -- the role played in the original TIDES by the
variational equations MathTIDES derives symbolically. Several tangent
vectors share every operation on the orbit itself (identical operations are
recorded once).

Chaos indicators
----------------
With delta the (first) tangent vector and u = (delta . delta') / (delta . delta)
= d ln|delta| / dt:

- MEGNO (Cincotta & Simo 2000): Y(t) = (2/t) int_0^t u(s) s ds and its time
  average <Y>(t) = (1/t) int_0^t Y(s) ds. <Y> tends to 2 for quasi-periodic
  orbits (0 for isochronous ones such as the harmonic oscillator) and grows
  like lambda t / 2 for chaotic ones. ``A = int u s ds`` is integrated as one
  more state variable (A' = u (t - t0)), so Y = 2 A / (t - t0) is exact at
  every output time; <Y> is the trapezoidal average of Y over the output
  times (accurate when dt resolves the fastest oscillation of Y). A does
  not depend on the size of delta, so it is unaffected by renormalisation.
- FLI (Froeschle, Lega & Gonczi 1997): max_{s <= t} ln|delta(s)|.
- Lyapunov exponents: ln|delta(t)| / (t - t0) for the largest one, and, with
  ``n_tangent = k`` vectors kept orthonormal by QR at every renormalisation
  (Benettin et al. 1980), the first k exponents.

The tangent vectors grow exponentially on chaotic orbits, so the
integration is split into segments (``renormalize_every``) at whose ends
they are renormalised (QR), keeping the accumulated logarithms.

Integrating backwards (``tend < tini``) all of them describe the reversed
flow: they measure the growth of delta per unit of elapsed time |t - t0|, so
a chaotic orbit has a positive exponent in both directions (the k-th exponent
backwards is minus the k-th smallest one forwards). A changes sign with t - t0
and Y = 2 A / (t - t0) needs no change.

Precision
---------
``integrate(precision="dd")`` or ``"mpfr"`` does everything in high precision.
The indicators do not need it to tell a regular orbit from a chaotic one; it
serves to follow a given chaotic orbit for longer (an error grows like
exp(lambda t), so twice the digits last about twice the time) and to use the
tangent vectors as derivatives of the solution with respect to the initial
state.

Example (Henon-Heiles)::

    from exotides.analysis.variational import VariationalSystem

    def henon_heiles(t, y, p):
        x, yy, px, py = y
        return [px, py, -x - 2 * x * yy, -yy - x * x + yy * yy]

    vs = VariationalSystem(henon_heiles, nvar=4)
    res = vs.integrate([0.0, 0.1, 0.5, 0.0], [], 0.0, 1000.0, 1.0)
    res.mean_megno[-1], res.mlce[-1]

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

from contextlib import nullcontext
from dataclasses import dataclass
import math

import numpy as np

from ._autodiff import Dual, add, is_zero, mul
from ..core import HAS_GMPY2, TidesSolver, dd_context, gmpy2, resolve_precision, state_context, to_mpfr
from ..forces import make_nbody_rhs
from ..generic import make_mincseries
from ..hierarchy import HierarchicalSystemTemplates


def _has_mpfr(*arrays):
    return HAS_GMPY2 and any(isinstance(x, gmpy2.mpfr) for a in arrays if a is not None for x in np.ravel(a))


def _logs(values):
    if values.dtype != object:
        return np.log(values)
    return np.array([gmpy2.log(x) for x in values], dtype=object)


def _orthonormalize(vectors):
    """
    Gram-Schmidt orthonormalisation of the rows of ``vectors``, and the size
    of the part of each one orthogonal to the previous ones (the diagonal of
    the QR decomposition, positive).
    """
    if vectors.dtype != object:
        q, r = np.linalg.qr(vectors.T)
        diagonal = np.diag(r)
        return (q * np.sign(diagonal)).T, np.abs(diagonal)
    basis, sizes = [], []
    for vector in vectors:
        # Twice: the second pass removes what cancellation leaves in the first.
        for _ in range(2):
            for unit in basis:
                vector = vector - np.dot(unit, vector) * unit
        size = gmpy2.sqrt(np.dot(vector, vector))
        basis.append(vector / size)
        sizes.append(size)
    return np.array(basis, dtype=object), np.array(sizes, dtype=object)


def variational_rhs(rhs, nvar, n_tangent=1, megno=True):
    """
    Right-hand side of the orbit plus ``n_tangent`` variational systems
    (and, with ``megno``, the MEGNO integral A, whose time origin is the last
    parameter), for tracing by ``make_mincseries``. State layout:
    ``[y (nvar), delta_1 (nvar), ..., delta_k (nvar), (A)]``.
    """
    def augmented(t, Y, p):
        y = Y[:nvar]
        # The MEGNO time origin is an extra, last parameter: not for rhs.
        p_rhs = list(p)[:-1] if megno else list(p)
        # The derivative along delta_k has the key k.
        result = [Dual.lift(x) for x in rhs(t, [Dual(y[i], {k: Y[nvar * (k + 1) + i] for k in range(n_tangent)})
                                                for i in range(nvar)], p_rhs)]
        if len(result) != nvar:
            raise ValueError(f"rhs returned {len(result)} derivatives, expected nvar={nvar}")
        out = [x.val for x in result] + [x.dots.get(k, 0.0) for k in range(n_tangent) for x in result]
        if megno:
            delta, delta_dot = Y[nvar:2 * nvar], out[nvar:2 * nvar]
            num, den = 0.0, 0.0
            for d, d_dot in zip(delta, delta_dot):
                num = add(num, mul(d, d_dot))
                den = add(den, d * d)
            t0 = p[len(p) - 1]
            out.append(0.0 if is_zero(num) else num / den * (t - t0))
        return out

    return augmented


# ---------------------------------------------------------------------------
# Integration driver
# ---------------------------------------------------------------------------

@dataclass
class VariationalResult:
    """
    Output of ``VariationalSystem.integrate``.

    Attributes
    ----------
    t : (M,) array
        Output times.
    states : (M, nvar) array
        The orbit.
    tangents : (M, k, nvar) array
        The tangent vectors as integrated (renormalised at segment ends).
    log_norms : (M, k) array
        ln of the size each tangent vector would have without
        renormalisation (for k > 1, of the Gram-Schmidt components:
        ln|R_ii| accumulated), with the initial vectors of unit size.
    megno : (M,) array
        Y(t); ``nan`` at t = t0.
    mean_megno : (M,) array
        <Y>(t) (trapezoidal time average of ``megno``).
    t0 : float
        Start time.

    In high precision they are arrays of ``gmpy2.mpfr`` (``dtype=object``).
    The properties work at that precision; set
    ``gmpy2.get_context().precision`` before computing with them yourself.
    """

    t: np.ndarray
    states: np.ndarray
    tangents: np.ndarray
    log_norms: np.ndarray
    megno: np.ndarray
    mean_megno: np.ndarray
    t0: float

    @property
    def fli(self):
        """Fast Lyapunov indicator max_{s <= t} ln|delta_1(s)|."""
        return np.maximum.accumulate(self.log_norms[:, 0])

    @property
    def mlce(self):
        """Finite-time largest Lyapunov exponent ln|delta_1(t)| / |t - t0|."""
        with np.errstate(divide="ignore", invalid="ignore"), state_context([self.t0]):
            return self.log_norms[:, 0] / np.abs(self.t - self.t0)

    @property
    def lyapunov_spectrum(self):
        """Finite-time estimates of the first k exponents at the last output time."""
        with state_context([self.t0]):
            return self.log_norms[-1] / abs(self.t[-1] - self.t0)


class VariationalSystem:
    """
    An ODE system together with its variational equations (module
    docstring), traced once.

    Parameters
    ----------
    rhs : callable
        ``rhs(t, y, p)`` as for ``make_mincseries``.
    nvar, npar : int
        Size of the state and of the parameter vector of ``rhs``.
    n_tangent : int
        Number of tangent vectors (1 for MEGNO/FLI/largest exponent; k for
        the first k Lyapunov exponents).
    use_numba : bool, "scalar", "vectorized" or None
        Passed to ``make_mincseries``.

    Attributes
    ----------
    precision : str or None
        Default ``precision`` of ``integrate`` (None; ``from_template`` sets
        its own).
    """

    def __init__(self, rhs, nvar, npar=0, n_tangent=1, use_numba=None):
        if n_tangent < 1 or n_tangent > nvar:
            raise ValueError(f"n_tangent must be between 1 and nvar={nvar}")
        self.nvar = nvar
        self.npar = npar
        self.n_tangent = n_tangent
        self.precision = None
        self.n_total = nvar * (1 + n_tangent) + 1
        self.mincseries = make_mincseries(variational_rhs(rhs, nvar, n_tangent), self.n_total,
                                          npar + 1, use_numba=use_numba)

    @classmethod
    def nbody(cls, n_bodies, relativity=None, oblate=(), forces=(), masses=None, n_tangent=1, use_numba=None):
        """
        Variational system of the N-body equations of exotides/forces.py
        (``relativity``: None, ``"pn"`` -- which then needs ``masses`` to
        choose the corrected pairs -- or ``"eih"``; ``oblate``; ``forces``).
        The parameter vector is the same as for
        ``exotides.forces.make_nbody_mincseries``.
        """
        rhs, nvar, npar = make_nbody_rhs(n_bodies, relativity, oblate, forces, masses)
        return cls(rhs, nvar, npar, n_tangent=n_tangent, use_numba=use_numba)

    @classmethod
    def from_template(cls, key, masses, *, elements=None, G=1.0, physics="newtonian", speed_of_light=None,
                      oblateness=None, forces=(), n_tangent=1, use_numba=None, precision=None):
        """
        Variational system, initial state and parameters, ``(system, y0,
        p)``, of the problem that ``HierarchicalSystemTemplates.solve_nbody``
        integrates for the same arguments::

            system, y0, p = VariationalSystem.from_template("star_planet_moon", masses, physics="eih",
                                                            speed_of_light=c)
            result = system.integrate(y0, p, 0.0, 1e3, 1.0)

        With ``precision="dd"`` or ``"mpfr"`` the initial conditions are
        computed in high precision too, and ``integrate`` uses it by default.
        """
        templates = HierarchicalSystemTemplates
        templates._check_physics(key, masses, physics, speed_of_light, stacklevel=4)
        resolve_precision(precision)
        with dd_context() if precision == "dd" else nullcontext():
            hierarchy, oblateness = templates._build_system(key, masses, elements, G, None, oblateness,
                                                            precision in ("dd", "mpfr"))
            y0, p, _ = hierarchy.generate()
            p = templates._append_physics_params(p, physics, speed_of_light, oblateness, forces)
        system = cls.nbody(len(masses), None if physics == "newtonian" else physics, oblateness or (), forces,
                           masses, n_tangent=n_tangent, use_numba=use_numba)
        system.precision = precision
        return system, y0, p

    def integrate(self, y0, p, tini, tend, dt, deltas=None, renormalize_every=None, seed=0,
                  precision=None, **solver_kwargs):
        """
        Integrate the orbit, its tangent vectors and the MEGNO integral.

        Parameters
        ----------
        y0, p : sequences
            Initial state and parameters of ``rhs``.
        tini, tend, dt : float
            As for ``TidesSolver.solve``, with ``tend - tini`` a whole number
            of steps ``dt``. ``tend < tini`` integrates backwards, whatever
            the sign of ``dt``.
        deltas : array of shape (k, nvar), optional
            Initial tangent vectors (orthonormalised here). Default: random
            (``seed``) orthonormal vectors.
        renormalize_every : float, optional
            Length of the segments at whose ends the tangent vectors are
            renormalised, rounded to a whole number of output steps.
            Default: 32 output steps. Make it short enough that
            lambda * renormalize_every stays well below ~700 (overflow).
        precision : {None, "double", "dd", "mpfr"}
            Arithmetic of the whole calculation, renormalisations included.
            ``"dd"`` is double-double (~32 digits, tolerance 1e-30 by
            default; needs a ``rhs`` with only ``+ - * /`` and integer or
            half-integer powers) and ``"mpfr"`` the current precision of
            ``gmpy2`` (give tolerances to match). Floats are then read as
            the decimals they print as. None takes that of the system
            (``precision`` attribute) or ``"mpfr"`` if there is an ``mpfr``
            among the inputs, ``"double"`` otherwise.
        **solver_kwargs
            Passed to ``TidesSolver`` (``tolrel``, ``tolabs``, ``maxord``,
            ...). Unless ``error_groups`` is given, the orbit, each tangent
            vector and the MEGNO integral are separate error-control groups:
            the tangent vectors grow exponentially between renormalisations
            and A grows like t^2 on chaotic orbits, and neither may loosen the
            tolerance of the orbit.

        Returns
        -------
        VariationalResult
        """
        precision = self.precision if precision is None else precision
        is_mpfr = resolve_precision(precision, solver_kwargs.pop("is_mpfr", None))
        if precision is None and (is_mpfr or is_mpfr is None and _has_mpfr(y0, p, deltas)):
            precision = "mpfr"
        if precision == "dd":
            solver_kwargs = {"tolrel": 1e-30, "tolabs": 1e-30, "maxord": 60, **solver_kwargs}
        with dd_context() if precision == "dd" else nullcontext():
            return self._integrate(y0, p, tini, tend, dt, deltas, renormalize_every, seed,
                                   precision or "double", solver_kwargs)

    def _integrate(self, y0, p, tini, tend, dt, deltas, renormalize_every, seed, precision, solver_kwargs):
        n, k = self.nvar, self.n_tangent
        high = precision != "double"
        number, dtype = (to_mpfr, object) if high else (float, np.float64)

        def array(values):
            values = np.asarray(values)
            return np.array([number(x) for x in values.ravel()], dtype=dtype).reshape(values.shape)

        y0 = array(y0)
        if y0.shape != (n,):
            raise ValueError(f"y0 must have {n} components")
        if deltas is None:
            deltas = np.random.default_rng(seed).normal(size=(k, n))
        deltas = np.atleast_2d(array(deltas))
        if deltas.shape != (k, n):
            raise ValueError(f"deltas must have shape ({k}, {n})")
        lengths = [math.sqrt(sum(float(x) ** 2 for x in d)) for d in deltas]
        deltas, sizes = _orthonormalize(deltas)
        if not all(size > 1e-12 * length for size, length in zip(sizes, lengths)):
            raise ValueError("deltas must be linearly independent")

        tini, tend, dt = number(tini), number(tend), number(dt)
        p_ext = np.append(array(p), tini)
        if "error_groups" not in solver_kwargs:
            solver_kwargs["error_groups"] = (
                [list(range(n))]
                + [list(range(n * (j + 1), n * (j + 2))) for j in range(k)]
                + [[self.n_total - 1]]
            )
        solver = TidesSolver(self.mincseries, self.n_total, self.npar + 1, precision=precision, **solver_kwargs)

        if (tend < tini) != (dt < 0):
            dt = -dt                # the direction is that of tend, as in TidesSolver
        n_out = int(round(float((tend - tini) / dt)))
        if n_out < 1 or abs(tini + n_out * dt - tend) > 1e-9 * max(1.0, abs(tend)):
            raise ValueError("tend - tini must be a whole number of output steps dt, at least one")
        per_segment = 32 if renormalize_every is None else max(1, int(round(abs(float(renormalize_every / dt)))))

        times, orbit, tangents, log_norms, area = [], [], [], [], []
        log_acc = array(np.zeros(k))
        state = np.concatenate([y0, deltas.ravel(), array([0.0])])
        start = 0
        while start < n_out:
            stop = min(start + per_segment, n_out)
            ta, tb = tini + start * dt, tini + stop * dt
            t_seg, s_seg = solver.solve(state, p_ext, ta, tb, dt)
            first = 0 if start == 0 else 1
            for t_val, s in zip(t_seg[first:], s_seg[first:]):
                d = s[n:n * (k + 1)].reshape(k, n)
                q, sizes = _orthonormalize(d)
                times.append(t_val)
                orbit.append(s[:n])
                tangents.append(d)
                log_norms.append(log_acc + _logs(sizes))
                area.append(s[-1])
            # The next segment starts from the orthonormal vectors.
            state = s_seg[-1].copy()
            state[n:n * (k + 1)] = q.ravel()
            log_acc = log_norms[-1]
            start = stop

        t = np.array(times)
        area = np.array(area)
        tau = t - tini
        megno, mean_megno = array(np.full((2, len(t)), np.nan))
        megno[1:] = 2 * area[1:] / tau[1:]
        y_for_mean = np.concatenate([array([0.0]), megno[1:]])
        half = number(0.5)
        mean_megno[1:] = np.cumsum(half * (y_for_mean[1:] + y_for_mean[:-1]) * np.diff(t)) / tau[1:]
        return VariationalResult(t=t, states=np.array(orbit), tangents=np.array(tangents),
                                 log_norms=np.array(log_norms), megno=megno, mean_megno=mean_megno, t0=tini)
