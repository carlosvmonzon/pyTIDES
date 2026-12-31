"""
exotides/analysis/ensemble.py

Parallel ensembles for parameter sweeps: many independent integrations (a
grid of masses or orbital elements, a MEGNO map, Monte Carlo initial
conditions) spread over worker processes.

Processes, not threads: the step loop of ``TidesSolver`` is Python code
that holds the interpreter lock, so threads would run one at a time. Each
worker imports exotides once and loads the Numba kernels from their disk
cache (``cache=True``), so the start-up cost (about a second per worker) is
paid once per worker, not per task; tasks shorter than that gain little.

What crosses process boundaries is pickled: the function must be defined at
module level (not a lambda or a closure; under Windows and macOS, whose
workers start a fresh interpreter, the calling script also needs the usual
``if __name__ == "__main__":`` guard), and so must every argument, which
rules out ``Force`` objects built on closures. Return only what is needed
(``summary``) when the full histories are large.

Results are those of the same runs made one after the other, in float64 and
in ``precision="dd"``. The workers do not inherit the precision set in
``gmpy2.get_context()``, where ``mpfr`` would run at the default 53 bits:
``solve_hierarchy_ensemble`` and ``megno_ensemble`` refuse it with more than
one worker (use ``"dd"``, much faster, or ``processes=1``), and a function
given to ``run_ensemble`` must set the precision itself.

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

import inspect
import io
import os
import pickle
import sys
import traceback
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from functools import partial

import numpy as np

from ..core import HAS_GMPY2, gmpy2, resolve_precision

#: Most workers a process pool accepts under Windows.
_WINDOWS_MAX_WORKERS = 61


def default_processes():
    """Number of usable CPUs (``os.process_cpu_count`` where available)."""
    count = getattr(os, "process_cpu_count", os.cpu_count)()
    return max(1, count or 1)


def _worker_count(processes, n_tasks):
    """Workers to start: ``processes`` (None: every CPU), no more than the tasks or the system allow."""
    if processes is None:
        processes = default_processes()
    elif processes < 1:
        raise ValueError(f"processes must be at least 1, got {processes}")
    if sys.platform == "win32":
        processes = min(processes, _WINDOWS_MAX_WORKERS)
    return min(int(processes), n_tasks)


class _TaskTraceback(Exception):
    """Cause given to the exception of a task: which one it was, and its traceback as text."""

    def __str__(self):
        return self.args[0]


class _Failure:
    """An exception raised by a task, in a form that reaches the calling process."""

    def __init__(self, exc):
        self.text = traceback.format_exc()
        try:
            pickle.loads(pickle.dumps(exc))
        except Exception:
            # Sending it as it is would break the pool.
            exc = RuntimeError(f"{type(exc).__name__}: {exc}")
        self.exc = exc

    def exception(self, index, task):
        description = repr(task)
        if len(description) > 500:
            description = description[:500] + "..."
        self.exc.__cause__ = _TaskTraceback(f"\ntask {index}: {description}\n{self.text}")
        return self.exc


def _run_chunk(function, tasks):
    results = []
    for task in tasks:
        try:
            results.append(function(task))
        except Exception as exc:
            results.append(_Failure(exc))
    return results


def _completed_chunks(function, tasks, processes, chunksize):
    """Yield ``(index of the first task, results)`` of each chunk as it finishes."""
    if processes <= 1:
        for index, task in enumerate(tasks):
            yield index, _run_chunk(function, [task])
        return
    with ProcessPoolExecutor(max_workers=processes) as pool:
        try:
            starts = {pool.submit(_run_chunk, function, tasks[i:i + chunksize]): i
                      for i in range(0, len(tasks), chunksize)}
            for future in as_completed(starts):
                yield starts[future], future.result()
        finally:
            # After an error, do not start the tasks still waiting.
            pool.shutdown(wait=False, cancel_futures=True)


def run_ensemble(function, tasks, processes=None, chunksize=1, progress=None, on_error="raise"):
    """
    ``[function(task) for task in tasks]``, in worker processes.

    Parameters
    ----------
    function : callable
        Defined at module level (see the module docstring).
    tasks : iterable
        Its arguments, one per call.
    processes : int, optional
        Number of workers. Default: every usable CPU; 1 runs here,
        sequentially. Windows allows 61 at most.
    chunksize : int
        Larger values send tasks in batches, which pays off for many short
        tasks.
    progress : callable, optional
        ``progress(done, total)``, called here each time a batch finishes,
        failed tasks included.
    on_error : {"raise", "return"}
        What to do when a task raises an exception: raise it here at once,
        without starting the tasks still waiting, or go on and return the
        exception in the place of its result, with one ``RuntimeWarning`` at
        the end that says how many failed and why the first one did. Its ``__cause__``, which Python
        prints with it, tells which task it was and where it failed. A
        failure of the pool itself (a function or result that cannot be
        pickled, a worker that dies) is always raised.

    Returns
    -------
    list
        The results, in the order of ``tasks``.
    """
    if on_error not in ("raise", "return"):
        raise ValueError(f"on_error must be 'raise' or 'return', got {on_error!r}")
    if chunksize < 1:
        raise ValueError(f"chunksize must be at least 1, got {chunksize}")
    tasks = list(tasks)
    results = [None] * len(tasks)
    failed = []
    done = 0
    for start, values in _completed_chunks(function, tasks, _worker_count(processes, len(tasks)), chunksize):
        for index, value in enumerate(values, start):
            if isinstance(value, _Failure):
                value = value.exception(index, tasks[index])
                if on_error == "raise":
                    raise value
                # The text is in its cause; the frames would keep the data of the task alive.
                value = value.with_traceback(None)
                failed.append(index)
            results[index] = value
        done += len(values)
        if progress is not None:
            progress(done, len(tasks))
    if failed:
        first = min(failed)
        kinds = ", ".join(f"{n} {name}" for name, n in Counter(type(results[i]).__name__ for i in failed).items())
        warnings.warn(f"{len(failed)} of {len(tasks)} tasks failed ({kinds}) and have their exception as result. "
                      f"The first one, task {first}: {results[first]}", RuntimeWarning, stacklevel=2)
    return results


def _contains_mpfr(value):
    """Whether there is an ``mpfr`` anywhere in the description of a system."""
    if isinstance(value, dict):
        value = value.values()
    elif isinstance(value, np.ndarray):
        value = value.ravel() if value.dtype == object else ()
    elif hasattr(value, "params"):          # a Force
        value = value.params
    elif not isinstance(value, (list, tuple)):
        return HAS_GMPY2 and isinstance(value, gmpy2.mpfr)
    return any(_contains_mpfr(item) for item in value)


#: Arguments that make the integration run in ``mpfr`` if they contain one and no precision is given.
_SYSTEM_ARGUMENTS = ("masses", "elements", "G", "speed_of_light", "oblateness", "forces", "deltas")


def _refuse_mpfr_workers(common, cases, processes):
    """Raise ``ValueError`` if a case would run in ``mpfr`` in a worker process (module docstring)."""
    if _worker_count(processes, len(cases)) <= 1:
        return
    for index, case in enumerate(cases):
        options = {**common, **case}
        is_mpfr = resolve_precision(options.get("precision"), options.get("is_mpfr"))
        if is_mpfr is None:
            is_mpfr = any(_contains_mpfr(options.get(name)) for name in _SYSTEM_ARGUMENTS)
        if is_mpfr:
            raise ValueError(
                f"case {index} runs in mpfr, but worker processes do not inherit the precision of gmpy2 and "
                "would compute it with 53 bits: use precision='dd' (~32 digits, much faster) or processes=1"
            )


def _solve_hierarchy_case(common, summary, case):
    from ..hierarchy import HierarchicalSystemTemplates
    with redirect_stdout(io.StringIO()):    # one description of the system per case
        result = HierarchicalSystemTemplates.solve_hierarchy(**{**common, **case})
    return result if summary is None else summary(*result)


def solve_hierarchy_ensemble(cases, processes=None, summary=None, chunksize=1, progress=None,
                             on_error="raise", **common):
    """
    Run ``HierarchicalSystemTemplates.solve_hierarchy`` once per case, in
    parallel and without its messages.

    Parameters
    ----------
    cases : sequence of dict
        Keyword arguments of each run (``masses``, ``elements``, ``tend``,
        ...); they override ``common``.
    processes, chunksize, progress, on_error :
        As for ``run_ensemble``.
    summary : callable, optional
        ``summary(t_hist, states, p_init, nodes)`` evaluated in the worker,
        whose value is returned instead of the full result (a module-level
        function, see the module docstring).
    **common
        Keyword arguments shared by every case (``key``, ``tolrel``, ...).

    Returns
    -------
    list
        One result (or summary) per case, in order.

    Example
    -------
    ::

        def final_state(t, states, p, nodes):
            return states[-1]

        if __name__ == "__main__":
            cases = [{"masses": [1.0, m, 1e-6]} for m in np.geomspace(1e-4, 1e-2, 32)]
            finals = solve_hierarchy_ensemble(cases, key="star_planet_moon",
                                              tend=1e3, dt=1.0, summary=final_state)
    """
    worker = partial(_solve_hierarchy_case, common, summary)
    cases = [dict(case) for case in cases]
    _refuse_mpfr_workers(common, cases, processes)
    return run_ensemble(worker, cases, processes=processes, chunksize=chunksize, progress=progress,
                        on_error=on_error)


def _megno_case(common, summary, case):
    from .variational import VariationalSystem
    options = {"tini": 0.0, **common, **case}
    names = inspect.signature(VariationalSystem.from_template).parameters
    system, y0, p = VariationalSystem.from_template(**{k: options.pop(k) for k in names if k in options})
    result = system.integrate(y0, p, **options)
    return result.mean_megno[-1] if summary is None else summary(result)


def megno_ensemble(cases, processes=None, summary=None, chunksize=1, progress=None, on_error="raise",
                   **common):
    """
    Final mean MEGNO of one hierarchical system per case, in parallel: the
    values of a stability map. It tends to 2 on regular orbits and grows
    with time on chaotic ones.

    Parameters
    ----------
    cases : sequence of dict
        Keyword arguments of ``VariationalSystem.from_template`` (``masses``,
        ``elements``, ``physics``, ...) and of ``VariationalSystem.integrate``
        (``tend``, ``dt``, ``renormalize_every``, ``tolrel``, ...; ``tini``
        is 0 by default); they override ``common``.
    processes, chunksize, progress, on_error :
        As for ``run_ensemble``.
    summary : callable, optional
        ``summary(result)`` of the ``VariationalResult``, evaluated in the
        worker, whose value is returned instead of the mean MEGNO: for
        another indicator, or several (a module-level function).
    **common
        Keyword arguments shared by every case.

    Returns
    -------
    list
        One value per case, in order.

    Example
    -------
    ::

        if __name__ == "__main__":
            cases = [{"masses": [1.0, m, 1e-6]} for m in np.geomspace(1e-4, 1e-2, 32)]
            megno = megno_ensemble(cases, key="star_planet_moon", tend=1e3, dt=1.0)
    """
    worker = partial(_megno_case, common, summary)
    cases = [dict(case) for case in cases]
    _refuse_mpfr_workers(common, cases, processes)
    return run_ensemble(worker, cases, processes=processes, chunksize=chunksize, progress=progress,
                        on_error=on_error)
