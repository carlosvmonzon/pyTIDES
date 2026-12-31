"""
tests/core/test_output_times.py

Output at given times (``TidesSolver.solve(times=...)``, and ``times`` in
``solve_nbody`` and ``solve_dd``), as in the C TIDES ``dp_tides_list``:

1. Irregular times, forwards and backwards, against the exact solution, with
   the times returned exactly as given.
2. On the points of a regular grid, the same states as with ``dt``, bit by bit.
3. ``tini`` is returned only if asked for; repeated times are repeated.
4. A terminal event ends the list at the event.
5. Through the template API, in every coordinates and precision.
6. Invalid lists raise.
"""

import math

import numpy as np
import pytest

from exotides.core import HAS_GMPY2, TidesSolver, gmpy2
from exotides.events import Event
from exotides.generic import make_mincseries
from exotides.hierarchy import HierarchicalSystemTemplates

OSCILLATOR = make_mincseries(lambda t, y, p: [y[1], -y[0]], 2, 0)


def solver(**options):
    return TidesSolver(OSCILLATOR, 2, 0, tolrel=1e-15, tolabs=1e-15, **options)


@pytest.mark.parametrize("sign", [1, -1])
def test_irregular_times(sign):
    times = sign * np.sort(np.random.default_rng(1).uniform(0.0, 30.0, 200))
    t, y = solver().solve([0.0, 1.0], [], 0.0, times=times)
    assert np.array_equal(t, times)
    assert np.max(np.abs(y - np.column_stack([np.sin(times), np.cos(times)]))) < 1e-13


def test_same_states_as_a_grid():
    grid, expected = solver().solve([0.0, 1.0], [], 0.0, 10.0, 0.5)
    t, y = solver().solve([0.0, 1.0], [], 0.0, times=grid)
    assert np.array_equal(t, grid) and np.array_equal(y, expected)


def test_initial_and_repeated_times():
    t, y = solver().solve([0.0, 1.0], [], 1.0, times=[1.0, 1.0, 2.0, 2.0, 2.5])
    assert t.tolist() == [1.0, 1.0, 2.0, 2.0, 2.5] and y.shape == (5, 2)
    assert np.array_equal(y[0], [0.0, 1.0]) and np.array_equal(y[2], y[3])
    t, y = solver().solve([0.0, 1.0], [], 1.0, times=[1.0])
    assert t.tolist() == [1.0] and np.array_equal(y, [[0.0, 1.0]])


def test_terminal_event():
    stop = Event(lambda t, y: y[1], name="quarter")
    run = solver()
    t, y = run.solve([0.0, 1.0], [], 0.0, times=[0.3, 1.0, 5.0], events=[stop])
    assert t[:2].tolist() == [0.3, 1.0] and len(t) == 3 and abs(t[2] - math.pi / 2) < 1e-12
    t, _ = run.solve([0.0, 1.0], [], 0.0, times=[5.0], events=[stop])
    assert len(t) == 1 and abs(t[0] - math.pi / 2) < 1e-12


@pytest.mark.parametrize("options", [{}, {"coordinates": "jacobi"}, pytest.param(
    {"precision": "dd"}, marks=pytest.mark.skipif(not HAS_GMPY2, reason="requires gmpy2"))])
def test_templates(options):
    times = [0.1, 0.25, 1.0, 1.7]
    problem = dict(tolrel=1e-14, tolabs=1e-14, **options)
    t, y, _, _ = HierarchicalSystemTemplates.solve_nbody("star_two_planets", [1.0, 1e-3, 2e-3], times=times, **problem)
    _, grid, _, _ = HierarchicalSystemTemplates.solve_nbody(
        "star_two_planets", [1.0, 1e-3, 2e-3], tend=1.7, dt=0.05, **problem)
    assert t.astype(float).tolist() == times
    if options.get("precision") == "dd":
        assert abs(t[0] - gmpy2.mpfr("0.1", 128)) < 1e-30
    assert np.max(np.abs((y - grid[[2, 5, 20, 34]]).astype(float))) < 1e-13


def test_invalid_lists_raise():
    run = solver()
    for times in ([], [1.0, 0.5], [-1.0, 1.0], [1.0, float("nan")]):
        with pytest.raises(ValueError):
            run.solve([0.0, 1.0], [], 0.0, times=times)
    with pytest.raises(TypeError, match="not both"):
        run.solve([0.0, 1.0], [], 0.0, 1.0, 0.1, times=[1.0])
    with pytest.raises(TypeError, match="needs"):
        run.solve([0.0, 1.0], [], 0.0, 1.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
