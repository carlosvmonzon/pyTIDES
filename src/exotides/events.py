"""
exotides/events.py

Generic event detection during integration (the ``events`` parameter of
``exotides.core.TidesSolver.solve``): zero crossings, minima and maxima of any
function of the state, plus convenience builders for collisions and closest
approaches in the N-body problem.

This ports the original C TIDES library's event-detection subsystem
(``doubEVENTS.c``/``mpfrEVENTS.c``: ``dp_tides_find_zeros``,
``dp_tides_find_extrema``, ``dp_tides_events``, etc., listed in
``libTIDES/doubEVENTS.h`` of the TIDES distribution and illustrated in its
``events.nb`` tutorial). The C version locates a zero of a user-supplied scalar function of
the state by root-finding directly on the dense Taylor polynomial already
computed for the current integration step (no re-integration or fixed-step
shrinking needed); ``TidesSolver.solve`` does the same here, bisecting on
its own ``horner`` evaluation within each accepted step. The function is
sampled at several points of the step, and its extremum searched for where
it comes close to zero without changing sign, so that two crossings within
one step (a grazing collision) are found too. Minima and maxima are the zeros
of the derivative of the function along the solution. The C version has the
Taylor series of the function and differentiates it; here the function is any
Python function of the state, and its derivative comes from central
differences of high order (10 in float64, more in higher precision) on the
polynomial of the step, which locates the pericentres of an e = 0.5 orbit
to about 1e-12 of its time unit.

Unlike REBOUND's collision handling (which merges or bounces particles
mid-simulation), pyTIDES targets a *fixed* hierarchy-template tree topology
(exotides/hierarchy.py) where merging two bodies would invalidate the tree
structure the rest of the system assumes. So collisions here are treated as
a *terminal* event: integration stops exactly at the moment of contact and
the caller decides what to do next (flag it, restart with a different
template, etc.), rather than the simulation silently continuing with a
mutated body list.

This file is a Python port of the event-detection subsystem of the original
C TIDES library (libTIDES/doubEVENTS.c and mpfrEVENTS.c in the TIDES
distribution), from the TIDES project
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

from .core import HAS_GMPY2, gmpy2

EVENT_KINDS = ("zero", "minimum", "maximum", "extremum")


class Event:
    """
    A zero crossing, or an extremum, watched for during ``TidesSolver.solve``.

    Parameters
    ----------
    function : callable
        ``function(t, v) -> scalar``, evaluated with the absolute time
        ``t`` and the current state vector ``v`` (length ``nvar``).
    kind : {"zero", "minimum", "maximum", "extremum"}
        Fire where the function crosses zero (default), or at its local
        minima, maxima, or both. The extrema need a function that is smooth
        along the solution: a squared distance rather than a distance, whose
        minimum is a kink when two bodies pass very close. It is also evaluated
        slightly outside the step (an eighth of it), before ``tini`` included.
    terminal : bool
        If True (default), integration stops exactly at the crossing --
        see ``TidesSolver.solve``'s ``events`` parameter. If False, the
        crossing is recorded in ``TidesSolver.last_events`` but
        integration continues.
    direction : int
        0 (default): trigger on any sign change. +1: only rising
        (function goes from negative to positive). -1: only falling.
        Only for ``kind="zero"``. Integrating backwards, rising and falling
        are along the integration.
    name : str, optional
        Label recorded in ``TidesSolver.last_events`` (defaults to the
        function's own ``__name__``).

    Every entry of ``last_events`` holds the ``time``, ``state``, ``name``
    and ``terminal`` flag, the ``kind`` found ("zero", "minimum" or
    "maximum") and the ``value`` of the function there.
    """

    def __init__(self, function, *, kind="zero", terminal=True, direction=0, name=None):
        if kind not in EVENT_KINDS:
            raise ValueError(f"kind must be one of {EVENT_KINDS}, got {kind!r}")
        if kind != "zero" and direction != 0:
            raise ValueError("direction only applies to kind='zero'")
        self.function = function
        self.kind = kind
        self.terminal = terminal
        self.direction = direction
        self.name = name or getattr(function, "__name__", "event")


def collision_event(body_i, body_j, radius_i, radius_j, *, name=None):
    """
    Terminal ``Event`` that fires when bodies ``body_i``/``body_j``
    (0-indexed, in the usual N-body state layout
    ``v[6*k+0..2] = x, y, z`` -- see exotides/nbody.py) come within
    ``radius_i + radius_j`` of each other -- a physical collision.
    """
    r_sum = radius_i + radius_j

    def _distance_minus_radii(t, v):
        dx = v[6 * body_j + 0] - v[6 * body_i + 0]
        dy = v[6 * body_j + 1] - v[6 * body_i + 1]
        dz = v[6 * body_j + 2] - v[6 * body_i + 2]
        r2 = dx * dx + dy * dy + dz * dz
        # In "mpfr" and "dd" runs v holds gmpy2.mpfr values.
        return (gmpy2.sqrt(r2) if HAS_GMPY2 and isinstance(r2, gmpy2.mpfr) else math.sqrt(r2)) - r_sum

    return Event(
        _distance_minus_radii, terminal=True, direction=-1,
        name=name or f"collision(body{body_i}, body{body_j})",
    )


def all_pairs_collision_events(n_bodies, radii):
    """
    One ``collision_event`` per unique pair of bodies, given a ``radii``
    sequence of length ``n_bodies`` (physical radius of each body, same
    length units as position).
    """
    events = []
    for i in range(n_bodies):
        for j in range(i + 1, n_bodies):
            events.append(collision_event(i, j, radii[i], radii[j]))
    return events


def closest_approach_event(body_i, body_j, *, terminal=False, name=None):
    """
    ``Event`` at every closest approach of ``body_i`` and ``body_j`` (the
    pericentres, for a planet and its star), in the usual N-body state
    layout. The ``value`` recorded is the **square** of their distance, which
    is smooth however close they pass.
    """
    def squared_distance(t, v):
        return sum((v[6 * body_j + c] - v[6 * body_i + c]) ** 2 for c in range(3))

    return Event(squared_distance, kind="minimum", terminal=terminal,
                 name=name or f"closest approach(body{body_i}, body{body_j})")
