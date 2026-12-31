"""
exotides/integrators/close_approach/switching.py

``KSSwitchingIntegrator``: Taylor integration of a chaotic few-body system
(Newtonian point masses, no hierarchy given) in which any pair can be
regularised with KS, chosen automatically at every step.

``KSRegularizedSystem`` (ks.py) regularises one given pair for the whole run,
and ``CloseApproachIntegrator`` (integrator.py) a binary of a fixed hierarchy
while it is eccentric. When a system breaks up, exchanges members and forms
new binaries, neither the pair nor the hierarchy is known in advance. Here,
after every step, it is decided whether to go on as before, to regularise
another pair or to go back to Cartesian coordinates. A Taylor method needs no
past steps, so a switch costs only the change of variables.

Which pair
----------
Each pair has the time scale tau = sqrt(l^3 / (G (m_i + m_j))), with l the
separation or, if the pair is bound and it is smaller, the semi-major axis.

    enter   the pair with the smallest tau, if it is below ``enter`` times
            that of any other pair
    leave   when another pair has a tau below ``leave`` times that of the
            regularised one

A bound pair is neither taken nor left inside r < a / 2, where the change of
variables loses more digits. The default thresholds, 0.8 and 0.5, were the
fastest of seven combinations tried on systems of 6, 8 and 10 bodies, with no
worse energy.

Equations, variables and error groups are those of ``KSRegularizedSystem``.
The whole loop is compiled (_fast_switching.py), so that it needs Numba.

Limits
------
Newtonian gravity in double precision only; one pair is regularised at a
time, so that a second tight binary, or a close triple encounter, is
integrated in Cartesian coordinates meanwhile; no events. In a chaotic system
two integrations of the same initial state end up differing, whatever their
accuracy: compare the energy, or statistics, not trajectories.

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

from ..._fast_nbody import HAS_NUMBA


class KSSwitchingIntegrator:
    """
    N-body integration with automatic KS regularisation of one pair at a time
    (module docstring).

    Parameters
    ----------
    n_bodies : int
        Two or more.
    tolrel, tolabs : float
        Tolerances, as in ``TidesSolver`` ("original" step size control, one
        error group per position and velocity vector, compensated summation).
    enter, leave : float
        Thresholds of the time scales, in (0, 1].
    maxord, minord : int
        Limits of the order, which follows from the tolerances.
    max_steps : int
        ``integrate`` raises ``RuntimeError`` if it needs more.

    The parameter vector is the N-body one, ``[G, m_0, ..., m_{N-1}]``, with
    positive masses. After each run, ``switches`` lists the changes of pair
    (``{"time", "pair"}``, ``None`` for Cartesian coordinates) and
    ``last_run_stats`` has ``accepted_steps``, ``cartesian_steps``,
    ``ks_steps``, ``switches`` and ``regularised_time``.
    """

    def __init__(self, n_bodies, tolrel=1e-14, tolabs=1e-14, enter=0.8, leave=0.5, maxord=40, minord=6,
                 max_steps=100_000_000):
        if n_bodies < 2:
            raise ValueError(f"n_bodies must be at least 2, got {n_bodies}")
        if not (0 < enter <= 1 and 0 < leave <= 1):
            raise ValueError(f"enter and leave must lie in (0, 1], got enter={enter}, leave={leave}")
        if not (tolrel > 0 and tolabs > 0):
            raise ValueError("tolrel and tolabs must be positive")
        if not HAS_NUMBA:
            raise ImportError("KSSwitchingIntegrator needs numba")
        from . import _fast_switching
        self._fast = _fast_switching
        self.n_bodies = n_bodies
        self.tolrel, self.tolabs = float(tolrel), float(tolabs)
        self.enter, self.leave = float(enter), float(leave)
        self.order = max(minord, min(maxord, math.ceil(-0.5 * math.log(min(tolrel, tolabs)) + 1.0)))
        self.max_steps = max_steps
        self.switches = []
        self.last_run_stats = {}

    def integrate(self, v_init, p, tini, tend, dt):
        """
        Integrate the state ``[x, y, z, vx, vy, vz]`` per body from ``tini`` to
        ``tend``, output every ``dt`` (a whole number of output steps, either
        sign). The barycentre need not be at rest: its uniform motion is taken
        out and put back. Returns ``(t, states)`` in the layout of ``v_init``.
        """
        n = self.n_bodies
        y, p = np.array(v_init, dtype=np.float64), np.asarray(p, dtype=np.float64)
        if y.shape != (6 * n,) or p.shape != (1 + n,):
            raise ValueError(f"{n} bodies need a state of {6 * n} numbers and the parameters [G, m_0, ..., m_{n - 1}]")
        G, m = p[0], p[1:]
        if not (G > 0 and np.all(m > 0)):
            raise ValueError("G and the masses must be positive")
        n_out = int(round((tend - tini) / dt))
        if n_out < 1 or abs(tini + n_out * dt - tend) > 1e-9 * max(1.0, abs(tend)):
            raise ValueError("tend - tini must be a whole, positive number of output steps dt")
        body = y.reshape(n, 6)
        x = body[:, :3]
        if any(np.array_equal(x[a], x[b]) for a in range(n) for b in range(a)):
            raise ValueError("two bodies start at the same position")

        centre = m @ body / m.sum()
        body -= centre
        # Backwards in time, the motion with the velocities reversed.
        sign = 1.0 if dt > 0 else -1.0
        body[:, 3:] *= sign
        states, switches, steps, ks_time, status, reached = self._fast.integrate_grid(
            y, G * m, abs(float(dt)), n_out, self.order, self.tolrel, self.tolabs, self.enter, self.leave,
            self.max_steps)

        self.switches = [{"time": tini + sign * t, "pair": None if i < 0 else (int(i), int(j))} for t, i, j in switches]
        self.last_run_stats = {"accepted_steps": int(steps.sum()), "cartesian_steps": int(steps[0]),
                               "ks_steps": int(steps[1]), "switches": len(self.switches), "regularised_time": ks_time}
        if status != self._fast.DONE:
            cause = f"more than max_steps={self.max_steps} steps" if status == self._fast.TOO_MANY_STEPS else "non-finite state"
            raise RuntimeError(f"{cause} at t = {tini + sign * reached:.6g}")
        elapsed = np.arange(n_out + 1) * dt
        states = states.reshape(n_out + 1, n, 6)
        states[:, :, 3:] *= sign
        states[:, :, :3] += centre[:3] + elapsed[:, None, None] * centre[3:]
        states[:, :, 3:] += centre[3:]
        return tini + elapsed, states.reshape(n_out + 1, 6 * n)
