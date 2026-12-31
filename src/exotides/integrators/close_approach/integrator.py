"""
exotides/integrators/close_approach/integrator.py

``CloseApproachIntegrator``: Taylor integration of a hierarchy whose
binaries may become very eccentric (an inner binary at the peak of a von
Zeipel-Lidov-Kozai cycle), choosing for every moment between the three
sets of variables the package has for such orbits. All three are
integrated by ``TidesSolver``; only the variables change:

* hierarchical Jacobi coordinates (exotides/jacobi.py), the normal mode,
  with any physics;
* KS regularisation of the eccentric pair (ks.py; Newtonian gravity), the
  other bodies in barycentric coordinates;
* a Sundman time transformation dt = r^(3/2) ds driven by the eccentric
  pair, in the same Jacobi coordinates (sundman.py), when the physics
  includes 1PN terms, oblate bodies or user forces, for which there is no
  KS formulation here.

Why
---
In Cartesian coordinates every pericentre passage of an eccentric orbit
costs many short steps, and the round-off grows like 1/(1 - e): at the
pericentre the kinetic and potential energies are both ~2/(1 - e) times
the orbital energy and cancel. The time transformation spreads the steps
along the orbit; KS does too and, since the regularised orbit is a harmonic
oscillator with its energy as a state variable, also removes the round-off
growth. Measured (inner binary a = 1, masses 1 and 0.5, third body of mass
1 at a = 10, 100 inner periods, tolerance 1e-14), relative energy error and
steps:

    e         Jacobi              Sundman (Jacobi)    KS
    0.5       8.7e-14  (3207)     2.0e-14  (1492)     7.1e-15  (814)
    0.9       7.4e-13  (6264)     6.5e-14  (2137)     5.4e-15  (840)
    0.999     4.8e-12  (13560)    9.0e-12  (3282)     1.6e-15  (856)
    0.99999   4.0e-10  (15980)    9.8e-11  (3591)     4.4e-15  (857)

(1.6e-5 in barycentric coordinates at e = 0.99999.) Both act on a single
pair, though: KS holds the other bodies in barycentric coordinates and the
time transformation follows the time scale of that pair only, so with
several binaries in the hierarchy the Jacobi coordinates remain the
general choice, and the regularised mode is kept for the binary that needs
it. Since regularising pays from moderate eccentricities on (above), the
default thresholds are low, ``e_enter`` = 0.9 and ``e_leave`` = 0.85. In a
ZLK cycle reaching 1 - e = 2.6e-3 the energy is kept to 1.4e-13 with them,
5.1e-13 with 0.99 and 0.98, and 1.1e-12 in Jacobi coordinates throughout.
With an oblate body (J2) and e = 0.95, the Sundman mode keeps it to 2.2e-13
in 2330 steps, against 7.7e-13 in 7293 steps in Jacobi coordinates.

Switching
---------
The candidates are the orbits of the tree that join two single bodies (the
binaries at the bottom of the hierarchy; every tree has at least one). In
Jacobi mode a terminal event (exotides/events.py) watches the osculating
eccentricity of every candidate and stops the integration exactly where one
of them rises through ``e_enter``; the integration goes on in the
regularised mode of that pair until its eccentricity falls through
``e_leave`` (located by an event in the fictitious time), and then in
Jacobi mode again. With ``e_leave`` below ``e_enter`` the short-period
oscillations of the osculating eccentricity cannot switch back and forth. A
Taylor method needs no past steps, so a switch costs only the change of
variables, which copies the relative vector of the pair from the Jacobi
vector of its orbit (and back) instead of subtracting barycentric
positions. The outputs stay on the grid ``tini + k dt`` whatever the
switches.

One pair is regularised at a time: if a second candidate becomes eccentric
meanwhile, it waits in the coordinates of the current mode until the first
one leaves, and is regularised then if it is still above ``e_enter``. Close encounters between bodies of different branches of the
tree are not watched.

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

from ...core import TidesSolver
from ...events import Event
from ...forces import append_force_params, jacobi_nbody_rhs, make_nbody_mincseries
from ...jacobi import JacobiTransform, make_jacobi_mincseries
from ...relativity import append_pn_params, pn_corrected_pairs
from ...zonal import append_zonal_params, zonal_structure
from .ks import KSRegularizedSystem, _L_u, cartesian_from_ks, ks_from_cartesian
from .sundman import TimeTransformedSystem, integrate_physical_time

PHYSICS = ("newtonian", "pn", "eih")
SUNDMAN_ALPHA = 1.5      # dt = r^alpha ds: steps of similar size along the orbit


def eccentricity(r, v, mu):
    """Osculating eccentricity of a relative orbit (3-sequences r, v; mu = G (m_i + m_j))."""
    x, y, z = (float(c) for c in r)
    vx, vy, vz = (float(c) for c in v)
    hx, hy, hz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    inv_r = 1.0 / math.sqrt(x * x + y * y + z * z)
    ex = (vy * hz - vz * hy) / mu - x * inv_r
    ey = (vz * hx - vx * hz) / mu - y * inv_r
    ez = (vx * hy - vy * hx) / mu - z * inv_r
    return math.sqrt(ex * ex + ey * ey + ez * ez)


class CloseApproachIntegrator:
    """
    Taylor integration of a hierarchy in Jacobi coordinates that
    regularises a bottom binary of the tree while its eccentricity is high
    (module docstring): KS with Newtonian gravity, a Sundman time
    transformation otherwise.

    Parameters
    ----------
    transform : JacobiTransform
        The hierarchy (masses and tree), e.g. ``JacobiTransform.from_tree``;
        see also ``from_tree`` and ``from_system``.
    G : float
    physics : {"newtonian", "pn", "eih"}
        Point-mass gravity, as in ``HierarchicalSystemTemplates``
        (``speed_of_light`` needed for "pn" and "eih").
    speed_of_light : float, optional
    oblateness : dict, optional
        Oblate bodies (exotides/zonal.py).
    forces : sequence of exotides.forces.Force
    e_enter, e_leave : float
        Eccentricities above which a candidate binary is regularised and
        below which it goes back to Jacobi mode (0 < e_leave < e_enter).
    use_numba : bool, "scalar", "vectorized" or None
        Passed to the series generators of every mode.
    **solver_kwargs
        Options of ``TidesSolver`` for every mode (``tolrel``, ``tolabs``,
        ...), except ``error_groups``, which each mode sets.

    Attributes
    ----------
    p : ndarray
        The parameter vector (G, masses, then the physics' parameters).
    method : str
        "ks" (Newtonian gravity) or "sundman": the regularised mode.
    switches : list of dict
        After ``integrate``: ``time``, ``to`` ("ks", "sundman" or
        "jacobi"), ``pair`` and ``eccentricity`` of every switch.
    last_run_stats : dict
        After ``integrate``: ``jacobi_steps``, ``regularised_steps``,
        ``regularised_time`` (physical time in the regularised mode) and
        ``switches``.
    """

    def __init__(self, transform, G=1.0, physics="newtonian", speed_of_light=None, oblateness=None, forces=(),
                 e_enter=0.9, e_leave=0.85, use_numba=None, **solver_kwargs):
        if physics not in PHYSICS:
            raise ValueError(f"physics must be one of {PHYSICS}, got {physics!r}")
        if physics != "newtonian" and speed_of_light is None:
            raise ValueError(f"physics={physics!r} requires speed_of_light")
        if not 0.0 < e_leave < e_enter:
            raise ValueError(f"need 0 < e_leave < e_enter, got e_leave={e_leave}, e_enter={e_enter}")
        if "error_groups" in solver_kwargs:
            raise ValueError("error_groups is set by each mode")
        n = transform.n
        self.transform = transform
        self.G = float(G)
        self.e_enter, self.e_leave = float(e_enter), float(e_leave)
        self.use_numba = use_numba
        self.solver_kwargs = solver_kwargs

        masses = [float(m) for m in transform.masses]
        relativity = None if physics == "newtonian" else physics
        oblate = zonal_structure(oblateness or (), n)
        forces = tuple(forces)
        p = [self.G, *masses]
        if relativity:
            p = append_pn_params(p, speed_of_light)
        if oblateness:
            p = append_zonal_params(p, oblateness, n_bodies=n)
        if forces:
            p = append_force_params(p, forces)
        self.p = np.array([float(x) for x in p])

        self.method = "ks" if (relativity is None and not oblate and not forces) else "sundman"
        if self.method == "ks":
            self.series = make_jacobi_mincseries(transform, use_numba=use_numba)
        else:
            self.series = make_nbody_mincseries(n, relativity=relativity, oblate=oblate, forces=forces,
                                                 use_numba=use_numba, orbits=transform.orbits)
            pn_pairs = pn_corrected_pairs(masses) if relativity == "pn" else ()
            orbits = transform.orbits
            self.rhs = lambda t, y, q: jacobi_nbody_rhs(t, y, q, orbits, relativity, oblate, pn_pairs, forces)

        # (Jacobi vector, inner body, outer body) of every orbit joining two
        # single bodies; the Jacobi vector is x_outer - x_inner.
        self.candidates = [(k, inner[0], outer[0]) for k, (inner, outer) in enumerate(transform.orbits, start=1)
                           if len(inner) == 1 and len(outer) == 1]
        self._modes = {}
        self.switches = []
        self.last_run_stats = {}

    @classmethod
    def from_tree(cls, masses, tree, G=1.0, **kwargs):
        return cls(JacobiTransform.from_tree(masses, tree), G, **kwargs)

    @classmethod
    def from_system(cls, system, ordered_nodes, G=None, **kwargs):
        return cls(JacobiTransform.from_system(system, ordered_nodes), system.G if G is None else G, **kwargs)

    def pair_mu(self, pair):
        """G (m_i + m_j) of a pair."""
        return self.G * (self.p[1 + pair[0]] + self.p[1 + pair[1]])

    def pair_eccentricities(self, W):
        """Osculating eccentricity of every candidate binary, ``{pair: e}``, from a Jacobi state."""
        return {(i, j): eccentricity(W[6 * k:6 * k + 3], W[6 * k + 3:6 * k + 6], self.pair_mu((i, j)))
                for k, i, j in self.candidates}

    def _enter_if_eccentric(self, W, t):
        """
        ``(mode, state)`` of the most eccentric candidate if it is at or
        above ``e_enter`` in the Jacobi state ``W`` (recorded as a switch),
        otherwise ``(None, None)``. The events of Jacobi mode only see a
        candidate *rise* through ``e_enter``, so this check is needed
        wherever that mode may start with one already above it.
        """
        eccentricities = self.pair_eccentricities(W)
        pair = max(eccentricities, key=eccentricities.get)
        if eccentricities[pair] < self.e_enter:
            return None, None
        mode = self.regularised_mode(pair)
        self.switches.append({"time": t, "to": mode.name, "pair": pair, "eccentricity": eccentricities[pair]})
        return mode, mode.enter(W, t)

    def regularised_mode(self, pair):
        """The (cached) regularised mode of a candidate binary: ``_KSMode`` or ``_SundmanMode``."""
        mode = self._modes.get(pair)
        if mode is None:
            k = next(k for k, i, j in self.candidates if (i, j) == pair)
            mode = (_KSMode if self.method == "ks" else _SundmanMode)(self, k, pair)
            self._modes[pair] = mode
        return mode

    def integrate(self, v_init, tini, tend, dt):
        """
        Integrate a barycentric state from ``tini`` to ``tend`` (a whole
        number of output steps ``dt``, either sign) and return ``(t,
        states)`` at ``tini + k dt`` in the barycentric layout.
        """
        n_out = int(round((tend - tini) / dt))
        if n_out < 1 or abs(tini + n_out * dt - tend) > 1e-9 * max(1.0, abs(tend)):
            raise ValueError("tend - tini must be a whole, positive number of output steps dt")
        v_init = np.asarray(v_init, dtype=np.float64)
        run = _Run(self, tini, dt, n_out, v_init)
        self.switches = []
        stats = {"jacobi_steps": 0, "regularised_steps": 0, "regularised_time": 0.0}

        t, W = float(tini), self.transform.to_jacobi(v_init)
        mode, Y = self._enter_if_eccentric(W, t)

        while run.index <= n_out:
            if mode is None:
                stop, steps = run.jacobi_segment(W, t)
                stats["jacobi_steps"] += steps
                if stop is None:
                    break
                t, W, pair = stop
                mode = self.regularised_mode(pair)
                Y = mode.enter(W, t)
                self.switches.append({"time": t, "to": mode.name, "pair": pair,
                                      "eccentricity": mode.eccentricity(Y)})
            else:
                t_enter = t
                stop, steps = run.regularised_segment(mode, Y, t)
                stats["regularised_steps"] += steps
                if stop is None:
                    stats["regularised_time"] += abs(run.grid(n_out) - t_enter)
                    break
                t, Y = stop
                stats["regularised_time"] += abs(t - t_enter)
                W = mode.leave(Y)
                self.switches.append({"time": t, "to": "jacobi", "pair": mode.pair,
                                      "eccentricity": mode.eccentricity(Y)})
                # Another candidate may have been waiting above e_enter.
                mode, Y = self._enter_if_eccentric(W, t)

        stats["switches"] = len(self.switches)
        self.last_run_stats = stats
        return np.array(run.times), np.array(run.states)


class _KSMode:
    """KS regularisation of one candidate binary (Newtonian gravity)."""

    name = "ks"

    def __init__(self, owner, k, pair):
        self.owner, self.k, self.pair = owner, k, pair
        self.mu = owner.pair_mu(pair)
        self.system = KSRegularizedSystem(owner.transform.n, pair=pair, use_numba=owner.use_numba)
        self.mincseries = self.system.mincseries
        self.n_total, self.t_index, self.npar = self.system.n_total, self.system.t_index, self.system.npar
        self.error_groups = self.system.default_error_groups()

    def enter(self, W, t):
        """KS state at time ``t`` of the Jacobi state ``W``; the pair's relative vector is its Jacobi vector."""
        owner, k = self.owner, self.k
        Y = self.system.to_ks(owner.transform.to_barycentric(W), owner.p, t)
        r, v = W[6 * k:6 * k + 3], W[6 * k + 3:6 * k + 6]
        Y[0:4], Y[4:8] = ks_from_cartesian(r, v)
        Y[8] = 0.5 * float(v @ v) - self.mu / float(np.linalg.norm(r))
        return Y

    def leave(self, Y):
        """Jacobi state of the KS state ``Y`` (the inverse of ``enter``)."""
        owner, k = self.owner, self.k
        W = owner.transform.to_jacobi(self.system.to_cartesian(Y, owner.p)[0])
        W[6 * k:6 * k + 3], W[6 * k + 3:6 * k + 6] = cartesian_from_ks(Y[0:4], Y[4:8])
        return W

    def eccentricity(self, Y):
        u = Y[0:4].tolist()
        w = Y[4:8].tolist()
        norm = u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3]
        return eccentricity(_L_u(u, u), [2.0 * c / norm for c in _L_u(u, w)], self.mu)

    def output(self, Y):
        return self.system.to_cartesian(Y, self.owner.p)[0]


class _SundmanMode:
    """Jacobi coordinates in the fictitious time of dt = r^(3/2) ds, r the separation of one binary."""

    name = "sundman"

    def __init__(self, owner, k, pair):
        self.owner, self.k, self.pair = owner, k, pair
        self.mu = owner.pair_mu(pair)
        n = owner.transform.n

        def g(y, _):
            r2 = y[6 * k] * y[6 * k] + y[6 * k + 1] * y[6 * k + 1] + y[6 * k + 2] * y[6 * k + 2]
            return r2 ** (0.5 * SUNDMAN_ALPHA)

        self.system = TimeTransformedSystem(owner.rhs, 6 * n, len(owner.p), g, use_numba=owner.use_numba)
        self.mincseries = self.system.mincseries
        self.n_total, self.t_index, self.npar = 6 * n + 1, 6 * n, len(owner.p)
        self.error_groups = owner.transform.error_groups() + [[6 * n]]

    def enter(self, W, t):
        return np.append(W, float(t))

    def leave(self, Y):
        return Y[:self.t_index].copy()

    def eccentricity(self, Y):
        k = self.k
        return eccentricity(Y[6 * k:6 * k + 3], Y[6 * k + 3:6 * k + 6], self.mu)

    def output(self, Y):
        return self.owner.transform.to_barycentric(Y[:self.t_index])


class _Run:
    """Output grid and bookkeeping of one ``CloseApproachIntegrator.integrate`` call."""

    def __init__(self, owner, tini, dt, n_out, v_init):
        self.owner = owner
        self.tini, self.dt, self.n_out = float(tini), float(dt), n_out
        self.index = 1                       # next output point to record
        self.times = [self.tini]
        self.states = [v_init.copy()]
        # Solver outputs are grid points (to round-off) except the stop
        # point of an event; "at a grid point" means to round-off.
        self.match = 1e-6 * abs(self.dt)
        self.exact = 1e-14 * max(abs(self.tini), abs(self.grid(n_out)), abs(self.dt))

    def grid(self, index):
        return self.tini + index * self.dt

    def pieces(self, t):
        """
        ``(end, step)`` of the next solver call from ``t``: the rest of the
        grid if ``t`` is the last grid point recorded, otherwise up to the
        next grid point first (after a switch).
        """
        if abs(t - self.grid(self.index - 1)) <= self.exact:
            return self.grid(self.n_out), self.dt
        end = self.grid(self.index)
        return end, end - t

    def record(self, state):
        self.times.append(self.grid(self.index))
        self.states.append(state)
        self.index += 1

    def catch_up(self, t, state):
        """Record ``state()`` if ``t`` is the next grid point (a switch exactly there); True when done."""
        if abs(t - self.grid(self.index)) <= self.exact:
            self.record(state())
        return self.index > self.n_out

    def jacobi_segment(self, W, t):
        """
        Integrate in Jacobi mode from ``(t, W)`` until the end of the grid or
        until a candidate's eccentricity rises through ``e_enter``. Returns
        ``(stop, steps)`` with ``stop = (t, W, pair)`` or None.
        """
        owner = self.owner
        tr = owner.transform
        solver = TidesSolver(owner.series, 6 * tr.n, len(owner.p), error_groups=tr.error_groups(),
                             **owner.solver_kwargs)
        events = []
        for c, (k, i, j) in enumerate(owner.candidates):
            def rises(_, v, k=k, mu=owner.pair_mu((i, j))):
                return eccentricity(v[6 * k:6 * k + 3], v[6 * k + 3:6 * k + 6], mu) - owner.e_enter
            events.append(Event(rises, terminal=True, direction=1, name=str(c)))
        steps = 0
        while not self.catch_up(t, lambda: tr.to_barycentric(W)):
            end, step = self.pieces(t)
            t_hist, W_hist = solver.solve(W, owner.p, t, end, step, events=events)
            steps += solver.last_run_stats["accepted_steps"]
            stopped = bool(solver.last_events)        # every event is terminal
            last = len(t_hist) - 1 if stopped else len(t_hist)
            for row in range(1, last):
                if self.index <= self.n_out and abs(t_hist[row] - self.grid(self.index)) <= self.match:
                    self.record(tr.to_barycentric(W_hist[row]))
            t, W = float(t_hist[-1]), W_hist[-1].copy()
            if stopped:
                _, i, j = owner.candidates[int(solver.last_events[-1]["name"])]
                return (t, W, (i, j)), steps
        return None, steps

    def regularised_segment(self, mode, Y, t):
        """
        Integrate in the regularised ``mode`` from ``(t, Y)`` until the end of
        the grid or until the pair's eccentricity falls through
        ``e_leave``. Returns ``(stop, steps)`` with ``stop = (t, Y)`` or None.
        """
        owner = self.owner

        def falls(_, v):
            return mode.eccentricity(v) - owner.e_leave

        leave = Event(falls, terminal=True, direction=-1, name="leave regularised mode")
        steps = 0
        while not self.catch_up(t, lambda: mode.output(Y)):
            end, step = self.pieces(t)
            times, Ys, stats = integrate_physical_time(
                mode.mincseries, mode.n_total, mode.t_index, mode.npar, Y, owner.p, t, end, step,
                stop_events=[leave], error_groups=mode.error_groups, **owner.solver_kwargs)
            steps += stats["accepted_steps"]
            for row in range(1, len(times)):
                self.record(mode.output(Ys[row]))
            if stats["stop"] is not None:
                Y = stats["stop"][1]
                return (float(Y[mode.t_index]), Y), steps
            t, Y = float(times[-1]), Ys[-1].copy()
        return None, steps
