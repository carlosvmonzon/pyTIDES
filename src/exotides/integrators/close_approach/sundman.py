"""
exotides/integrators/close_approach/sundman.py

Sundman-type time transformations, dt = g(y) ds, for orbits that come very
close (an inner binary with e -> 1 in a von Zeipel-Lidov-Kozai cycle, a
close encounter): the Taylor series is expanded in the fictitious time s,

    dy/ds = g(y) f(t, y, p),        dt/ds = g(y),

with the physical time t carried as one more state variable. With g small
where the motion is fast the steps in s stay of similar size along the
orbit instead of shrinking at every pericentre passage, and the error made
around the pericentre (where the truncation error of an ordinary step
concentrates) no longer dominates the global error.

Choices of g (``TimeTransformedSystem.nbody``):

* ``g = r_ij**alpha`` for one pair (i, j): alpha = 1 is Sundman's
  transformation (s is proportional to the eccentric anomaly of a Kepler
  orbit), alpha = 3/2 makes steps of similar *size* along the orbit for
  Taylor methods (s close to the mean anomaly weighted by the local
  timescale), alpha = 2 gives the true anomaly.
* ``g = U**(-alpha)`` with U = sum m_i m_j / r_ij over all pairs, the
  time transformation of the logarithmic-Hamiltonian / algorithmic
  regularisation methods (Mikkola & Tanikawa 1999; Preto & Tremaine 1999):
  no pair needs to be singled out.

This is a time transformation only, not a regularisation: the equations in
s are still singular at a collision (KS regularisation would remove that).
For e very close to 1 it removes the steep cost of the pericentre passages.

Output is at physical times tini + k dt: each output time is reached with a
terminal event of ``TidesSolver.solve`` on the t variable (bisection on the
step's Taylor polynomial) and then polished with a second-order Taylor
correction in s, so the reported states lie on the requested times to
round-off. Starting a new ``solve`` for every output time costs a little
when outputs are much denser than the steps; for that use, output in s
directly with ``TidesSolver`` and ``self.mincseries``.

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

from ...core import TidesSolver
from ...events import Event
from ...forces import make_nbody_rhs
from ...generic import make_mincseries


def sundman_rhs(rhs, nvar, g):
    """
    Right-hand side in the fictitious time s for ``make_mincseries``: the
    state is ``[y, t]`` (length ``nvar + 1``), ``rhs(t, y, p)`` is the
    original system and ``g(y, p)`` the (positive) time-transformation
    function, both written with traced operations.
    """
    def transformed(s, Y, p):
        y = list(Y[:nvar])
        t = Y[nvar]
        w = g(y, p)
        f = list(rhs(t, y, p))
        if len(f) != nvar:
            raise ValueError(f"rhs returned {len(f)} derivatives, expected nvar={nvar}")
        return [w * fi for fi in f] + [w]
    return transformed


def pair_distance_power(i, j, alpha=1.0):
    """``g(y, p) = r_ij**alpha`` for an N-body state ``[x, y, z, vx, vy, vz]`` per body."""
    if i == j:
        raise ValueError("the pair needs two different bodies")

    def g(y, p):
        d = [y[6 * j + c] - y[6 * i + c] for c in range(3)]
        r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        return r2 ** (0.5 * alpha)
    return g


def inverse_potential_power(n_bodies, alpha=1.0):
    """
    ``g(y, p) = U**(-alpha)``, U = sum over pairs of m_i m_j / r_ij with the
    masses ``p[1:1 + n_bodies]`` of the N-body parameter layout.
    """
    def g(y, p):
        U = 0.0
        for i in range(n_bodies):
            for j in range(i + 1, n_bodies):
                d = [y[6 * j + c] - y[6 * i + c] for c in range(3)]
                r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
                U = U + p[1 + i] * p[1 + j] * r2 ** -0.5
        return U ** (-alpha)
    return g


class TimeTransformedSystem:
    """
    An ODE system integrated in the fictitious time s of dt = g(y) ds
    (module docstring), traced once.

    Parameters
    ----------
    rhs : callable
        ``rhs(t, y, p)`` as for ``exotides.generic.make_mincseries``.
    nvar, npar : int
        Size of the state and of the parameter vector.
    g : callable
        ``g(y, p)``, positive along the orbit, with traced operations.
    use_numba : bool, "scalar", "vectorized" or None
        Passed to ``make_mincseries``.

    Attributes
    ----------
    mincseries : callable
        Taylor-coefficient generator of the transformed system (state
        ``[y, t]``), for direct use with ``TidesSolver``.
    last_run_stats : dict
        After ``integrate``: total ``accepted_steps``, ``rejected_steps``
        and ``coefficient_evals`` over all its ``solve`` calls.
    """

    def __init__(self, rhs, nvar, npar, g, use_numba=None):
        self.nvar = nvar
        self.npar = npar
        self.mincseries = make_mincseries(sundman_rhs(rhs, nvar, g), nvar + 1, npar, use_numba=use_numba)
        self.last_run_stats = {}

    @classmethod
    def nbody(cls, n_bodies, pair=None, alpha=None, relativity=None, oblate=(), forces=(), masses=None,
              use_numba=None):
        """
        N-body equations of exotides/forces.py (same ``relativity``,
        ``oblate``, ``forces`` and parameter vector as
        ``make_nbody_mincseries``; ``relativity="pn"`` needs ``masses``)
        with ``g = r_ij**alpha`` for ``pair=(i, j)`` (default alpha 3/2)
        or, without a pair, ``g = U**(-alpha)`` (default alpha 1).
        """
        rhs, nvar, npar = make_nbody_rhs(n_bodies, relativity, oblate, forces, masses)
        if pair is None:
            g = inverse_potential_power(n_bodies, 1.0 if alpha is None else alpha)
        else:
            i, j = pair
            if not (0 <= i < n_bodies and 0 <= j < n_bodies):
                raise ValueError(f"pair {pair} out of range for {n_bodies} bodies")
            g = pair_distance_power(i, j, 1.5 if alpha is None else alpha)
        return cls(rhs, nvar, npar, g, use_numba=use_numba)

    def integrate(self, y0, p, tini, tend, dt, **solver_kwargs):
        """
        Integrate from physical time ``tini`` to ``tend`` with output every
        ``dt`` (``tend - tini`` a whole number of output steps, either sign).

        ``solver_kwargs`` go to ``TidesSolver`` (``tolrel``, ``tolabs``,
        ...); unless ``error_groups`` is given, the orbit and the time are
        separate error-control groups (t grows without bound and must not
        loosen the tolerance of the orbit).

        Returns ``(t, states)`` like ``TidesSolver.solve``, with the states
        of the original system (without t).
        """
        n = self.nvar
        y0 = np.asarray(y0, dtype=np.float64)
        if y0.shape != (n,):
            raise ValueError(f"y0 must have {n} components")
        if "error_groups" not in solver_kwargs:
            solver_kwargs["error_groups"] = [list(range(n)), [n]]
        times, states, self.last_run_stats = integrate_physical_time(
            self.mincseries, n + 1, n, self.npar, np.append(y0, float(tini)), p, tini, tend, dt, **solver_kwargs)
        return times, states[:, :n]


def _coefficients(mincseries, n_total, state, p, order):
    XVAR = np.zeros((order + 1, n_total + 1))
    mincseries(0.0, state, p, XVAR, order, order)
    return XVAR[1:, 1:]


def _polish(mincseries, n_total, t_index, state, p, target):
    """Move the state along s until t equals target (second-order Taylor)."""
    residual = target - state[t_index]
    if residual == 0.0:
        return state
    c1, c2 = _coefficients(mincseries, n_total, state, p, 2)
    ds = residual / c1[t_index]
    ds = residual / (c1[t_index] + c2[t_index] * ds)
    new = state + ds * (c1 + ds * c2)
    new[t_index] = target
    return new


def integrate_physical_time(mincseries, n_total, t_index, npar, state0, p, tini, tend, dt, stop_events=(),
                            **solver_kwargs):
    """
    Integrate a system written in a fictitious time s, whose physical time
    is the state variable ``t_index`` (with dt/ds > 0), and return the full
    states at the physical times ``tini + k dt`` (module docstring).

    ``stop_events`` are terminal ``Event``s whose functions take ``(s,
    state)``: when one of them fires, the integration stops exactly there
    and returns the outputs reached so far.

    Returns ``(times, states, stats)``: ``stats`` sums ``accepted_steps``,
    ``rejected_steps`` and ``coefficient_evals`` over the ``solve`` calls,
    and ``stats["stop"]`` is ``(name, state)`` of the stop event that ended
    the integration (its physical time is ``state[t_index]``), or None.
    """
    if not all(evt.terminal for evt in stop_events):
        raise ValueError("stop_events must be terminal events")
    p = np.asarray(p, dtype=np.float64)
    state = np.array(state0, dtype=np.float64)
    n_out = int(round((tend - tini) / dt))
    if n_out < 1 or abs(tini + n_out * dt - tend) > 1e-9 * max(1.0, abs(tend)):
        raise ValueError("tend - tini must be a whole, positive number of output steps dt")
    solver = TidesSolver(mincseries, n_total, npar, **solver_kwargs)

    g0 = _coefficients(mincseries, n_total, state, p, 1)[0][t_index]
    if not g0 > 0.0:
        raise ValueError("dt/ds must be positive at the initial state")
    s = 0.0
    rate = 1.0 / g0          # running estimate of ds/dt
    direction = 1.0 if dt > 0 else -1.0
    times, states = [float(tini)], [state.copy()]
    counters = ("accepted_steps", "rejected_steps", "coefficient_evals")
    stats = {key: 0 for key in counters}
    stats["stop"] = None
    for k in range(1, n_out + 1):
        target = tini + k * dt

        def reached(_, v, target=target):
            return v[t_index] - target

        event = Event(reached, terminal=True, name="output time")
        watched = [event, *stop_events]
        factor = 2.0
        while True:
            remaining = target - state[t_index]
            # A step may land on the target itself (no sign change for the
            # event to see) or a hair past it: the polish finishes.
            if remaining * direction <= 1e-15 * max(1.0, abs(target)):
                break
            span = factor * remaining * rate
            s_hist, v_hist = solver.solve(state, p, s, s + span, span, events=watched)
            for key in counters:
                stats[key] += solver.last_run_stats.get(key, 0)
            state, s = v_hist[-1].copy(), s_hist[-1]
            if solver.last_events:
                # Every watched event is terminal: the one recorded last
                # stopped the integration.
                if solver.last_events[-1]["name"] != event.name:
                    stats["stop"] = (solver.last_events[-1]["name"], state)
                    return np.array(times), np.array(states), stats
                break
            # Not there yet: dt/ds is smaller here than on average (near a
            # pericentre or a collision), so ask for geometrically longer
            # spans in s instead of creeping towards the target.
            factor *= 2.0
        state = _polish(mincseries, n_total, t_index, state, p, target)
        rate = s / (state[t_index] - tini)
        times.append(target)
        states.append(state.copy())
    return np.array(times), np.array(states), stats
