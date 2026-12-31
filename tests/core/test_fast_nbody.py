"""
tests/core/test_fast_nbody.py

Verification for the optional Numba-accelerated Newtonian core
(src/exotides/_fast_nbody.py, dispatched from exotides.nbody.nbody_mincseries).

If Numba isn't installed, this is a no-op (HAS_NUMBA is False and
nbody_mincseries already falls back to the pure-Python core transparently
-- nothing to verify here in that case).

Checks:
1. Every Taylor coefficient is the same, bit by bit, as in the pure-Python
   core, for random states of 1 to 10 bodies, close pairs included.
2. The choice of the Numba core, automatic or by hand (``use_numba="scalar"``/``"vectorized"``).

Run as a script, it also times the pure-Python and the Numba cores for
several body counts N (``run_scaling_study``). The per-order force loop is
O(N^2), so the speedup changes with N. It is a measurement and not a test,
since a loaded machine would make it fail.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

from exotides.core import TidesSolver
from exotides.hierarchy import HierarchicalSystemTemplates
from exotides.nbody import nbody_mincseries, _nbody_mincseries_core
from exotides import _fast_nbody

# tests/ on sys.path for the shared helpers package, also when this file runs as a script.
_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from helpers import build_system  # noqa: E402


def build_ring_system(n_planets, G=1.0):
    """
    A central star with ``n_planets`` S-type planets at increasing
    semi-major axes (total bodies = ``n_planets + 1``), built directly via
    ``HierarchicalSystem`` (``helpers.build_system``) rather than a named
    ``exotides.hierarchy`` catalog template. The catalog caps out at 5 bodies
    (3 stars/2 planets/1 moon, see ``src/exotides/hierarchy.py``'s
    ``MAX_STARS``/``MAX_PLANETS``/``MAX_MOONS``); the underlying N-body
    engine this module accelerates has no such limit (``nbody_mincseries``
    loops over a fully generic ``N``, see ``docs/design-notes.md`` section
    4) -- this builder exists purely to scale N past what the catalog
    documents, for this execution-time study.
    """
    bodies = [{"name": "Star", "mass": 1.0}]
    for k in range(n_planets):
        bodies.append({
            "name": f"Planet{k}", "mass": 1.0e-3, "parent_name": "Star",
            "elements": {
                "a": 1.0 + 0.3 * k, "e": 0.05, "i": 0.02 * (k % 4),
                "lan": 0.1 * k, "aop": 0.0, "ta": 0.0,
            },
        })
    return build_system(bodies, G=G)


def _pure_python_mincseries(t, v, p, XVAR, ORDER, MO):
    return _nbody_mincseries_core(t, v, p, XVAR, ORDER, MO)


@pytest.mark.parametrize("n_bodies", [1, 2, 3, 5, 10])
def test_coefficients_are_bit_identical(n_bodies):
    if not _fast_nbody.HAS_NUMBA:
        pytest.skip("numba is not installed")
    rng = np.random.default_rng(n_bodies)
    order, max_order = 20, 24
    for separation in (None, 1e-5) if n_bodies > 1 else (None,):
        v = rng.normal(size=6 * n_bodies)
        if separation is not None:
            v[6:9] = v[:3] + separation * rng.normal(size=3)
        p = np.concatenate(([39.5], 10.0 ** rng.uniform(-6, 1, n_bodies)))
        pure = np.zeros((max_order + 1, 6 * n_bodies + 1))
        _pure_python_mincseries(0.3, v, p, pure, order, max_order)
        for core in (None, "scalar", "vectorized"):
            fast = np.zeros_like(pure)
            nbody_mincseries(0.3, v, p, fast, order, max_order, use_numba=core)
            assert np.array_equal(fast[:order + 1], pure[:order + 1]), f"use_numba={core!r}"


def test_choice_of_core(monkeypatch):
    if not _fast_nbody.HAS_NUMBA:
        pytest.skip("numba is not installed")
    used = []
    for name in ("_fast_newtonian_core", "_fast_newtonian_core_scalar",
                 "_fast_linear_core", "_fast_linear_core_vectorized"):
        def recorder(*args, name=name, core=getattr(_fast_nbody, name)):
            used.append(name)
            return core(*args)
        monkeypatch.setattr(_fast_nbody, name, recorder)

    run = {"tend": 0.2, "dt": 0.1}
    solve = HierarchicalSystemTemplates.solve_nbody
    masses = [1.0, 1e-3, 1e-3]
    cores = {"barycentric": ("_fast_newtonian_core_scalar", "_fast_newtonian_core"),
             "jacobi": ("_fast_linear_core", "_fast_linear_core_vectorized")}
    for coordinates, (scalar, vectorized) in cores.items():
        states = []
        for use_numba, expected in ((None, scalar), (True, scalar), ("scalar", scalar), ("vectorized", vectorized)):
            used.clear()
            states.append(solve("star_two_planets", masses, use_numba=use_numba, coordinates=coordinates, **run)[1])
            assert set(used) == {expected}
            assert np.array_equal(states[0], states[-1])

    for bad in ({"use_numba": "vectorised"}, {"use_numba": "vectorised", "coordinates": "jacobi"},
                {"use_numba": "vectorised", "physics": "eih", "speed_of_light": 1e4},
                {"use_numba": "scalar", "precision": "dd"}):
        with pytest.raises(ValueError, match="use_numba"):
            solve("star_two_planets", masses, **bad, **run)


# Total body counts to probe in the scaling study (a central star plus 1..15
# planets). Pair count P = N*(N-1)/2 grows quadratically, which is what the
# per-order force loop in src/exotides/nbody.py actually scales with.
BODY_COUNTS = (2, 3, 4, 6, 8, 10, 12, 16)


def _time_solver(mincseries_func, v_init, p_init, solver_settings, tend, dt):
    solver = TidesSolver(mincseries_func=mincseries_func, nvar=len(v_init), npar=len(p_init), **solver_settings)
    t0 = time.perf_counter()
    solver.solve(v_init, p_init, tini=0.0, tend=tend, dt=dt)
    return time.perf_counter() - t0


def run_scaling_study():
    """
    Times the Numba and pure-Python cores across ``BODY_COUNTS``, returning
    one ``(n_bodies, pair_count, pure_time, fast_time, speedup)`` tuple per
    size.
    """
    solver_settings = dict(tolrel=1e-13, tolabs=1e-13, maxord=24, minord=8)
    tend, dt = 3.0, 0.5

    # Warm up the JIT once before timing anything (first call pays
    # compilation cost; every body count after this reuses the same
    # compiled float64 core, since Numba specializes on argument dtypes,
    # not array shapes).
    v_init, p_init, _ = build_ring_system(1)
    _time_solver(nbody_mincseries, v_init, p_init, solver_settings, tend=0.5, dt=0.5)

    rows = []
    for n_bodies in BODY_COUNTS:
        n_planets = n_bodies - 1
        pair_count = n_bodies * (n_bodies - 1) // 2
        v_init, p_init, _ = build_ring_system(n_planets)

        fast_time = _time_solver(nbody_mincseries, v_init, p_init, solver_settings, tend, dt)
        pure_time = _time_solver(_pure_python_mincseries, v_init, p_init, solver_settings, tend, dt)
        speedup = pure_time / fast_time if fast_time > 0 else float("inf")
        rows.append((n_bodies, pair_count, pure_time, fast_time, speedup))
    return rows


def main():
    if not _fast_nbody.HAS_NUMBA:
        print("Numba is not installed -- nbody_mincseries falls back to the pure-Python "
              "core transparently. Nothing to verify.")
        return

    for n_bodies in (1, 2, 3, 5, 10):
        test_coefficients_are_bit_identical(n_bodies)
    print("Numba and pure-Python coefficients are the same bit by bit: OK\n")

    print(f"{'N bodies':>9}  {'pairs':>6}  {'pure[s]':>9}  {'numba[s]':>9}  {'speedup':>8}")
    for n_bodies, pair_count, pure_time, fast_time, speedup in run_scaling_study():
        print(f"{n_bodies:>9}  {pair_count:>6}  {pure_time:>9.3f}  {fast_time:>9.3f}  {speedup:>7.2f}x")


if __name__ == "__main__":
    main()
