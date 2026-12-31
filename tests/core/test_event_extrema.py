"""
tests/core/test_event_extrema.py

Minima and maxima of a function along the solution (``Event(kind=...)``,
``closest_approach_event``), as in the C TIDES ``dp_tides_find_extrema``:

1. Pericentres and apocentres of Kepler orbits, from e = 0.01 to 0.99, at the
   multiples of half a period, none missed and none repeated; also backwards.
2. An integration that starts at an extremum does not report it.
3. ``minimum``/``maximum`` select, and terminal ones stop the integration.
4. In double-double and mpfr, times to the working precision.
5. Two bodies that ignore each other (independent oscillators) pass 1e-6
   apart, far closer than the length of a step.
6. An event exactly at the end of a step is found once.
7. Invalid arguments raise.
"""

import math

import numpy as np
import pytest

from exotides.core import HAS_GMPY2, TidesSolver, gmpy2
from exotides.events import Event, closest_approach_event
from exotides.generic import make_mincseries


def kepler(t, y, p):
    r3 = (y[0] * y[0] + y[1] * y[1]) ** -1.5
    return [y[2], y[3], -y[0] * r3, -y[1] * r3]


KEPLER = make_mincseries(kepler, 4, 0)


def radius_squared(t, y):
    return y[0] * y[0] + y[1] * y[1]


def orbit(e, half_turns=0):
    """State at pericentre, or after an odd number of half turns at apocentre."""
    s = 1.0 if half_turns % 2 == 0 else -1.0
    return [s * (1.0 - s * e), 0.0, 0.0, s * math.sqrt((1.0 + s * e) / (1.0 - s * e))]


def extrema(y0, tend, kind="extremum", tini=0.0, **options):
    solver = TidesSolver(KEPLER, 4, 0, **{"tolrel": 1e-15, "tolabs": 1e-15, **options})
    solver.solve(y0, [], tini, tend, tend - tini, events=[Event(radius_squared, kind=kind, terminal=False)])
    return solver.last_events


@pytest.mark.parametrize("e", [0.01, 0.3, 0.9, 0.99])
def test_pericentres_and_apocentres(e):
    for direction in (1, -1):
        hits = extrema(orbit(e), direction * 20.5 * math.pi)
        assert [hit["kind"] for hit in hits] == ["maximum", "minimum"] * 10
        times = direction * np.array([hit["time"] for hit in hits])
        error = np.max(np.abs(times - math.pi * np.arange(1, 21)))
        values = np.array([hit["value"] for hit in hits])
        expected = np.tile([(1 + e) ** 2, (1 - e) ** 2], 10)
        print(f"e = {e}: worst time error {error:.1e}")
        # The orbit itself drifts by round-off, more at high eccentricity, and a
        # nearly circular orbit has a flat distance.
        assert error < 1e-11 / min(e, 1.0 - e)
        assert np.max(np.abs(values / expected - 1.0)) < 1e-11 / (1.0 - e)


def test_start_at_an_extremum():
    for half_turns in (0, 1):
        for e in (0.05, 0.5, 0.8):
            assert extrema(orbit(e, half_turns), 3.0) == []


def test_kinds_and_terminal():
    assert [hit["kind"] for hit in extrema(orbit(0.5), 13.0, "minimum")] == ["minimum"] * 2
    assert [hit["kind"] for hit in extrema(orbit(0.5), 13.0, "maximum")] == ["maximum"] * 2
    solver = TidesSolver(KEPLER, 4, 0, tolrel=1e-15, tolabs=1e-15)
    t, y = solver.solve(orbit(0.5), [], 0.0, 100.0, 1.0, events=[Event(radius_squared, kind="maximum")])
    assert abs(t[-1] - math.pi) < 1e-11 and np.allclose(y[-1][:2], [-1.5, 0.0], atol=1e-11)


@pytest.mark.skipif(not HAS_GMPY2, reason="requires gmpy2")
@pytest.mark.parametrize("precision, bits, tolerance", [("dd", 128, 1e-28), ("mpfr", 170, 1e-40)])
def test_high_precision(precision, bits, tolerance):
    with gmpy2.context(gmpy2.get_context(), precision=bits):
        y0 = [gmpy2.mpfr("0.5"), gmpy2.mpfr(0), gmpy2.mpfr(0), gmpy2.sqrt(gmpy2.mpfr(3))]
        hits = extrema(y0, gmpy2.mpfr(7), precision=precision, tolrel=tolerance / 100, tolabs=tolerance / 100,
                       maxord=70, tini=gmpy2.mpfr(0))
        errors = [abs(hit["time"] - k * gmpy2.const_pi()) for k, hit in enumerate(hits, start=1)]
        print(precision, [f"{float(x):.1e}" for x in errors])
        assert len(errors) == 2 and max(errors) < tolerance


def test_closest_approach_within_a_step():
    # x = -+cos t, at a constant distance of 1e-6 in y: they pass at t = pi/2, 3 pi/2.
    series = make_mincseries(lambda t, y, p: [c for b in (0, 6) for c in (*y[b + 3:b + 6], -y[b], 0.0, 0.0)], 12, 0)
    v0 = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1e-6, 0.0, 0.0, 0.0, 0.0]
    solver = TidesSolver(series, 12, 0)
    solver.solve(v0, [], 0.0, 6.0, 0.7, events=[closest_approach_event(0, 1)])
    assert len(solver.last_events) == 2
    for hit, t in zip(solver.last_events, (0.5 * math.pi, 1.5 * math.pi)):
        assert abs(hit["time"] - t) < 1e-11 and abs(hit["value"] - 1e-12) < 1e-20
        assert hit["kind"] == "minimum" and hit["name"] == "closest approach(body0, body1)"


@pytest.mark.parametrize("kind", ["zero", "minimum"])
def test_event_at_the_end_of_a_step(kind):
    ends = []

    def recording(t, *args):
        ends.append(t)
        return KEPLER(t, *args)

    TidesSolver(recording, 4, 0).solve(orbit(0.3), [], 0.0, 10.0, 10.0)
    target = ends[4]
    function = {"zero": lambda t, y: t - target, "minimum": lambda t, y: (t - target) ** 2}[kind]
    solver = TidesSolver(KEPLER, 4, 0)
    solver.solve(orbit(0.3), [], 0.0, 10.0, 10.0, events=[Event(function, kind=kind, terminal=False)])
    assert len(solver.last_events) == 1 and abs(solver.last_events[0]["time"] - target) < 1e-12


def test_invalid_arguments_raise():
    with pytest.raises(ValueError, match="kind"):
        Event(radius_squared, kind="min")
    with pytest.raises(ValueError, match="direction"):
        Event(radius_squared, kind="minimum", direction=1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
