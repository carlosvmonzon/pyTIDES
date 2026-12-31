"""
tests/analysis/test_ensemble.py

Parallel ensembles (exotides/analysis/ensemble.py): a mass sweep run in two worker
processes gives exactly the results of the same runs made one after the
other here, summaries are evaluated in the workers, MEGNO sweeps match
VariationalSystem, and errors in a task reach the caller, identified, or
take the place of its result.
"""

import math

import numpy as np
import pytest

from exotides.analysis.ensemble import _worker_count, megno_ensemble, run_ensemble, solve_hierarchy_ensemble
from exotides.analysis.variational import VariationalSystem
from exotides.hierarchy import HierarchicalSystemTemplates
from exotides.nbody import compute_energy

COMMON = dict(key="star_planet_moon", tend=20.0, dt=5.0, tolrel=1e-13, tolabs=1e-13)
CASES = [{"masses": [1.0, m, 1e-6]} for m in (1e-4, 1e-3, 3e-3)]


def test_parallel_matches_sequential(capfd):
    runs = [solve_hierarchy_ensemble(CASES, processes=n, **COMMON) for n in (1, 2)]
    assert capfd.readouterr().out == ""         # silent, in the workers too
    for case, *results in zip(CASES, *runs):
        t_ref, states_ref, _, _ = HierarchicalSystemTemplates.solve_hierarchy(**COMMON, **case)
        for t, states, _, _ in results:
            assert np.array_equal(t, t_ref)
            assert np.array_equal(states, states_ref)


def test_summary_runs_in_workers():
    energies = solve_hierarchy_ensemble(CASES, processes=2, summary=_energy_drift, **COMMON)
    assert len(energies) == len(CASES)
    assert all(isinstance(e, float) and e < 1e-11 for e in energies)


def _energy_drift(t, states, p, nodes):
    G, masses = p[0], p[1:4]
    e0 = compute_energy(states[0], masses, G)
    return float(abs(compute_energy(states[-1], masses, G) - e0) / abs(e0))


def test_generic_function_and_errors():
    assert run_ensemble(math.factorial, range(8), processes=2) == [math.factorial(k) for k in range(8)]
    assert run_ensemble(math.factorial, [3], processes=4) == [6]
    with pytest.raises(ValueError):
        run_ensemble(math.factorial, [3, -1], processes=2)


class _Unpicklable(Exception):
    """Pickles, but cannot be rebuilt from its message alone."""

    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")


def _fragile(x):
    if x == 3:
        raise ValueError("bad case")
    if x == 5:
        raise _Unpicklable(7, "lost")
    return x * x


@pytest.mark.parametrize("processes, chunksize", [(1, 1), (2, 3)])
def test_failed_tasks(processes, chunksize):
    calls = []
    with pytest.warns(RuntimeWarning, match="2 of 8 tasks failed .*first one, task 3: bad case") as caught:
        results = run_ensemble(_fragile, range(8), processes=processes, chunksize=chunksize, on_error="return",
                               progress=lambda done, total: calls.append((done, total)))
    assert len(caught) == 1 and "1 ValueError" in str(caught[0].message) and "1 RuntimeError" in str(caught[0].message)
    assert [r for r in results if not isinstance(r, Exception)] == [0, 1, 4, 16, 36, 49]
    assert isinstance(results[3], ValueError) and str(results[3]) == "bad case"
    assert "task 3: 3" in str(results[3].__cause__) and "_fragile" in str(results[3].__cause__)
    assert isinstance(results[5], RuntimeError) and "7: lost" in str(results[5])

    done = [d for d, _ in calls]
    assert done == sorted(set(done)) and calls[-1] == (8, 8)
    assert len(calls) == math.ceil(8 / chunksize)

    with pytest.raises(ValueError, match="bad case") as info:
        run_ensemble(_fragile, range(5), processes=processes, chunksize=chunksize)
    assert "task 3: 3" in str(info.value.__cause__)


def test_unpicklable_function_is_raised():
    with pytest.raises(Exception, match="pickle|local object"):
        run_ensemble(lambda x: x, range(3), processes=2, on_error="return")


def test_arguments(monkeypatch):
    assert run_ensemble(math.factorial, []) == []
    for wrong in ({"processes": 0}, {"processes": -3}, {"chunksize": 0}, {"on_error": "ignore"}):
        with pytest.raises(ValueError):
            run_ensemble(math.factorial, [1, 2], **wrong)
    monkeypatch.setattr("sys.platform", "win32")
    assert _worker_count(100, 1000) == 61
    monkeypatch.setattr("sys.platform", "linux")
    assert _worker_count(100, 1000) == 100
    assert _worker_count(100, 7) == 7


def _indicators(result):
    return result.megno[-1], result.mlce[-1]


def test_megno_ensemble():
    options = dict(key="star_planet_moon", tend=20.0, dt=0.5, tolrel=1e-12)
    cases = CASES[:2] + [{**CASES[0], "tini": 20.0, "tend": 0.0}]
    means = megno_ensemble(cases, processes=2, **options)
    pairs = megno_ensemble(cases, processes=2, summary=_indicators, **options)
    for case, mean, pair in zip(cases, means, pairs):
        system, y0, p = VariationalSystem.from_template("star_planet_moon", case["masses"])
        ref = system.integrate(y0, p, case.get("tini", 0.0), case.get("tend", 20.0), 0.5, tolrel=1e-12)
        assert mean == ref.mean_megno[-1]
        assert pair == (ref.megno[-1], ref.mlce[-1])

    with pytest.warns(RuntimeWarning, match="1 of 2 tasks failed .*requires 3 masses"):
        bad = megno_ensemble([CASES[0], {"masses": [1.0, 1e-3]}], processes=1, on_error="return", **options)
    assert bad[0] == means[0] and isinstance(bad[1], Exception)


def _final_state(t, states, p, nodes):
    return states[-1]


def test_mpfr_needs_one_process():
    gmpy2 = pytest.importorskip("gmpy2")
    mpfr = gmpy2.mpfr
    options = dict(key="star_planet_moon", tend=0.2, dt=0.1)
    elements = HierarchicalSystemTemplates.default_elements("star_planet_moon", masses=CASES[0]["masses"])
    inside = {**elements, 1: {**elements[1], "a": mpfr(elements[1]["a"])}}
    in_mpfr = [{**CASES[1], "precision": "mpfr"}, {**CASES[1], "is_mpfr": True},
               {"masses": [mpfr(1), 1e-3, 1e-6]}, {**CASES[1], "G": mpfr(1)}, {**CASES[1], "elements": inside}]
    for ensemble in (solve_hierarchy_ensemble, megno_ensemble):
        for case in in_mpfr:
            with pytest.raises(ValueError, match="case 1 runs in mpfr.*'dd'"):
                ensemble([CASES[0], case], processes=2, on_error="return", **options)

    # In one process it keeps the precision set here, and dd works in the workers.
    with gmpy2.context(gmpy2.get_context(), precision=150):
        state, = solve_hierarchy_ensemble(CASES[:1], processes=1, summary=_final_state, precision="mpfr",
                                          tolrel=1e-20, tolabs=1e-20, **options)
        assert state[0].precision == 150
    dd = dict(options, precision="dd", summary=_final_state)
    mixed = [CASES[0], {"masses": [mpfr(1), 1e-3, 1e-6]}]
    for a, b in zip(solve_hierarchy_ensemble(mixed, processes=1, **dd),
                    solve_hierarchy_ensemble(mixed, processes=2, **dd)):
        assert list(a) == list(b)
