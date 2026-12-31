# pyTIDES: a Taylor-series integrator for small-N gravitational systems

A high-precision, variable-stepsize, variable-order N-body solver using the **TIDES**
(Taylor Integration of Differential EquationS) Taylor-series method (Abad et al. 2012), as a
Python-first package for the gravitational N-body problem with small N. It is built around
**hierarchical systems** of stars, planets and moons: a general builder turns the description
of any hierarchy (each body's parent and Keplerian elements) into barycentric initial
conditions, and a catalog of 22 named, ready-to-use templates (star-planet-moon, binary and
triple stars with S-type/P-type planets, up to 5 bodies) covers the common cases without
hand-rolled initial conditions.

**This is deliberately not a general-purpose N-body package.** The Taylor-series integrator
itself (`src/exotides/core.py`'s `TidesSolver`) and the gravitational N-body generator it drives
(`src/exotides/nbody.py`'s `nbody_mincseries`) are generic: no built-in notion of "hierarchy"
and no hard cap on the number of bodies. What's actually scoped to hierarchies is everything
built *on top* of that engine: the template catalog (`src/exotides/hierarchy.py`), the
binary-tree (Jacobi-type) construction used to turn a tree of Keplerian elements into
barycentric initial conditions (`HierarchicalSystem._build_subsystems()`/`_place()` in `src/exotides/orbital.py`),
the pairwise 1PN correction, the plotting helpers, and the choice to always treat a collision as terminal
(see Features Guide §6) rather than merging bodies. See
[`docs/design-notes.md`](docs/design-notes.md) for the precise, code-level breakdown of what is
and isn't hierarchy-specific, plus how pyTIDES relates to the wider Taylor-integration/N-body
literature and lineage, and [`docs/mathematics.pdf`](docs/mathematics.pdf) for the equations and the
numerical method.

It supports **double precision** and **arbitrary (multiple) precision** (via `gmpy2`),
an optional **Numba**-accelerated fast path, **1PN relativity** (a pairwise correction or the
full Einstein-Infeld-Hoffmann equations) and **oblate bodies** (zonal harmonics J2, J3, J4, ...), all through the same
`HierarchicalSystemTemplates` API. Taylor series generators for other ODE systems can be built
from a right-hand side written as an ordinary Python function (Features Guide §8), and user forces
can be added to the N-body equations (§10). Around the integrator: hierarchical Jacobi
coordinates (§9), variational equations with MEGNO, FLI and Lyapunov exponents (§11), an
integrator for binaries that become very eccentric, which switches to KS regularisation or a
Sundman time transformation while they are (§12), compiled double-double arithmetic (~32
digits, §13), averaged equations of hierarchical systems of any number of bodies (§14) and
parallel parameter sweeps (§15).

---

## Directory Structure

```text
pyTIDES/                        # this package's root (pyproject.toml lives here)
├── pyproject.toml              # Package manifest (src layout; deps + mpfr/fast/test/dev extras; ruff/pytest config)
├── MANIFEST.in                 # sdist-only inclusions (LICENSE, COPYING, CHANGELOG.md, figures/hierarchy_diagrams/*.png)
├── LICENSE                     # GPLv3-or-later (full text; identical to COPYING)
├── COPYING                     # GPLv3-or-later (full text; same convention as the original C TIDES)
├── CHANGELOG.md                # Keep a Changelog-style release notes
├── .pre-commit-config.yaml     # ruff check, run on commit (see Development below)
├── .github/
│   └── workflows/tests.yml     # CI: ruff lint + pytest matrix (Ubuntu/Windows x Python)
├── src/
│   └── exotides/               # The installable package (`import exotides`)
│       │                       # --- what the rest builds on: solver, equations, physics, systems ---
│       ├── core.py             # TidesSolver + Taylor-series algebra (mul_mc, pow_mc_c, ...)
│       ├── events.py           # Zero-crossing/collision event detection during integration
│       ├── generic/            # Taylor series of arbitrary ODEs written in Python:
│       │   ├── mincseries.py   #   make_mincseries, the series generator
│       │   ├── tracing.py      #   records the elementary operations of a right-hand side
│       │   └── _fast_tape.py   #   optional Numba interpreter of recorded operation lists
│       ├── nbody.py            # Newtonian N-body Taylor-series generator, state pack/unpack
│       ├── _fast_nbody.py      # Optional Numba-JIT accelerated Newtonian core
│       ├── relativity.py       # 1PN: pairwise "dominant mass" correction and full EIH equations
│       ├── zonal.py            # Oblate bodies (zonal harmonics J2, J3, ..., arbitrary fixed spin axes)
│       ├── forces.py           # N-body right-hand side with relativity, zonal harmonics and user forces
│       ├── orbital.py          # Keplerian <-> Cartesian conversion + HierarchicalSystem builder
│       ├── jacobi.py           # Hierarchical Jacobi coordinates of the tree (transform + series generator)
│       ├── hierarchy.py        # HierarchicalSystemTemplates catalog (22 named configurations)
│       ├── plotting.py         # trajectories, orbital elements, Newtonian vs PN, chaos, stability maps, secular, energy error
│       │                       # --- extensions built on the above, imported by nothing else ---
│       ├── integrators/        # Alternatives to TidesSolver:
│       │   ├── close_approach/ #   binaries that become very eccentric:
│       │   │   ├── integrator.py   # CloseApproachIntegrator: Jacobi coordinates <-> KS or Sundman mode
│       │   │   ├── ks.py           # Kustaanheimo-Stiefel regularisation of one pair
│       │   │   └── sundman.py      # Sundman-type time transformations dt = g(y) ds
│       │   └── doubledouble.py #   double-double (~32 digits) arithmetic for TidesSolver
│       └── analysis/           # Studying the dynamics beyond one trajectory:
│           ├── variational.py  #   variational equations, MEGNO, FLI, Lyapunov exponents
│           ├── secular.py      #   averaged hierarchies of N bodies, singly averaged triples
│           ├── _autodiff.py    #   derivatives of right-hand sides while they are traced (forward mode)
│           └── ensemble.py     #   parallel ensembles (process pool) for parameter sweeps
├── tests/                      # One subfolder per subject, mirroring the package:
│   ├── core/                   #   solver, precision, events, generic right-hand sides, Kepler/Lorenz/three-body references
│   ├── physics/                #   1PN (pairwise and EIH), oblate bodies, user forces
│   ├── hierarchy/              #   template catalog, initial conditions, Jacobi coordinates, real systems, Kozai-Lidov
│   ├── integrators/            #   double-double; close_approach/: KS, Sundman, automatic switch
│   ├── analysis/               #   variational equations, averaged hierarchies, ensembles
│   └── helpers/                # Test-only support code (system builders, orbital analysis, ...);
│                               # never imported by exotides itself, so it isn't installed/shipped
├── docs/
│   ├── mathematics.pdf         # The equations integrated, the numerical method and the approximations made (LaTeX source: mathematics.tex)
│   └── design-notes.md         # Lineage, comparisons (heyoka, REBOUND, kozai, SecularMultiple), honest limitations
├── figures/                    # Plots/animations from the verification suite (created automatically)
│   └── hierarchy_diagrams/     # Committed exception: the catalog diagrams below, tracked in git
└── README.md
```

## Getting Started

### Prerequisites

`exotides` is published on [PyPI](https://pypi.org/project/exotides/). For normal use, this
pulls in `numpy` and `matplotlib` automatically (both are plain `dependencies` in
`pyproject.toml`):
```bash
pip install exotides
```

Optional extras (declared in `pyproject.toml`):
```bash
pip install "exotides[mpfr]"   # + gmpy2, arbitrary-precision ("mpfr") integration
pip install "exotides[fast]"   # + numba, faster Newtonian integration (see Features Guide §5)
```

If you want to develop or contribute (run the test suite, use the scripts under `tests/`,
or edit the source and see changes immediately), install from source in editable mode instead,
from `pyTIDES/` (this package's root):
```bash
pip install -e .
pip install -e ".[test]"   # + pytest, pytest-cov (see Running the Verification Suite)
pip install -e ".[dev]"    # + ruff, pre-commit (see Development below)
pip install -e ".[mpfr,fast,test,dev]"   # everything
```

No C compiler is required for any of the above: the whole Python-side integrator (including
the Numba-accelerated path) is pure Python/JIT, with no build step.

### Development

Linting is `ruff check` (config in `pyproject.toml`'s `[tool.ruff]`), and it is deliberately
lint-only: no auto-formatter, since some modules use intentional manual alignment (see the
config's own comment for why). After `pip install -e ".[dev]"`, set up the pre-commit hook once
per clone:
```bash
pre-commit install
```
This runs `ruff check --fix` automatically on every commit. CI (`.github/workflows/tests.yml`)
runs the same lint check plus the full pytest matrix on every push/PR.

---

## Features Guide

### 1. Double and Multiple Precision
The integration precision is chosen by `TidesSolver(is_mpfr=...)`, or by name with
`precision="double"`, `"dd"` (double-double, §13) or `"mpfr"`:
- `is_mpfr=None` (default): auto-detects from whether `v_init`/`p_init` passed to `solve()` already
  hold `gmpy2.mpfr` values.
- `is_mpfr=False`/`True`: forces double/arbitrary precision regardless of how `v_init`/`p_init` were
  built, converting them up front via `exotides.core.to_mpfr` when needed.

Initial conditions are built in plain `float64` unless they are built from `gmpy2.mpfr` inputs:
`HierarchicalSystem(G=gmpy2.mpfr(...))` with `mpfr` masses and elements, or `pack_state` with
`mpfr` positions and velocities, keep arbitrary precision from the very start. That matters for
unstable or chaotic configurations (see `tests/core/test_lagrange_three_body.py`), because
`is_mpfr=True` alone integrates a `float64`-rounded starting point at higher precision.

Set the target precision with `gmpy2.get_context().precision = BITS` before solving.
- **Double precision**: energy errors down to the round-off level ($\approx 10^{-15}$ on short
  integrations; $10^{-13}$-$10^{-12}$ over $10^4$ orbits of a hierarchical triple or 2+2
  quadruple at `tol = 1e-14`).
- **Multiple precision**: energy conservation to $10^{-40}$ or smaller, with a matching tolerance.

With a hierarchy template, `solve_nbody` and `solve_hierarchy` take a `precision` argument:
```python
solve = HierarchicalSystemTemplates.solve_nbody
solve("star_planet_moon", masses, tend=20, dt=1)                     # float64
solve("star_planet_moon", masses, tend=20, dt=1, precision="dd")     # ~32 digits, compiled (§13)
gmpy2.get_context().precision = 200
solve("star_planet_moon", masses, tend=20, dt=1, precision="mpfr", tolrel=1e-40, tolabs=1e-40, maxord=60)
```
`"dd"` and `"mpfr"` read the inputs as the decimals written and compute the initial conditions at
high precision too, and return `gmpy2.mpfr` arrays. Both work with every physics, `oblateness`,
`forces` and `coordinates` (in `"dd"`, forces without `sin`, `cos`, `exp` or `log`); `"dd"` sets its
own tolerance, 1e-30.
`solve_hierarchy(..., is_mpfr=True)` still integrates `float64` initial conditions in `mpfr`, and so
does setting it on the solver `make_nbody_solver` returns before calling `.solve()`:
```python
v_init, p_init, nodes = HierarchicalSystemTemplates.initial_conditions("star_planet", masses, elements=elements)
solver = HierarchicalSystemTemplates.make_nbody_solver("star_planet")
solver.is_mpfr = True
t_hist, states = solver.solve(v_init, p_init, tini=0.0, tend=13.0, dt=0.02)
```

### 2. Vector Coordinate Handling
`src/exotides/nbody.py` provides:
- `pack_state(positions, velocities)`: $(N,3)$ position/velocity arrays -> flat $(6N,)$ state vector.
- `unpack_state(flat_state)`: flat state (or trajectory, shape $(steps, 6N)$) -> position/velocity arrays.

`src/exotides/core.py` provides the mpfr/float64-aware helpers shared by every `mincseries_func`
(not just N-body): `to_mpfr` (scalar), `as_float64`/`vector_norm` (arrays, for display/analysis
code downstream of an `is_mpfr=True` integration; see their docstrings).

### 3. Keplerian Elements & Hierarchical System Builder
Build a hierarchical N-body system (e.g. Sun-Earth-Moon) as a tree of Keplerian elements:
```python
from exotides.orbital import HierarchicalSystem

sys = HierarchicalSystem(G=1.0)
sys.add_body("Sun", mass=1.0)
sys.add_body(
    "Earth", mass=3.0e-6, parent_name="Sun",
    elements={'a': 1.0, 'e': 0.0, 'i': 0.0, 'lan': 0.0, 'aop': 0.0, 'ta': 0.0},
)
sys.add_body(
    "Moon", mass=3.7e-8, parent_name="Earth",
    elements={'a': 0.00257, 'e': 0.0, 'i': 0.0897, 'lan': 0.0, 'aop': 0.0, 'ta': 0.0},
)
v_init, p_init, ordered_nodes = sys.generate()
```
`HierarchicalSystem` resolves all orbits into absolute, barycentric positions/velocities (total
linear momentum zero to round-off) using hierarchical (Jacobi-type) coordinates (see the note
below). Each body's elements describe the orbit of its *subsystem's* barycenter (the body plus
anything bound to it on tighter orbits) around the barycenter of everything interior to it, so
the Earth's elements above are those of the Earth-Moon barycenter. The same builder handles
hierarchies outside the template catalog, such as a 2+2 quadruple.

### 4. 1PN Relativistic Correction and Oblate Bodies
A pairwise "dominant mass" 1PN correction (`src/exotides/relativity.py`) reproduces general-relativistic
apsidal precession, verified against the textbook formula
$\Delta\varpi_{\text{orbit}} = 6\pi GM / (c^2 a (1-e^2))$:
```python
from exotides.hierarchy import HierarchicalSystemTemplates

t_hist, states, p_init, nodes = HierarchicalSystemTemplates.solve_nbody(
    "star_planet", [1.0, 1.0e-6], elements={0: None, 1: {"a": 1.0, "e": 0.4, "i": 0.0, "lan": 0.0, "aop": 0.0, "ta": 0.0}},
    tend=100.0, dt=0.1, physics="pn", speed_of_light=1.0e4,
)
```
`physics="pn"` can be used with *any* catalog template, not just a bare two-body system. It's a
simplified, reduced two-body-per-pair approximation (not a full Einstein-Infeld-Hoffmann
treatment): for each pair, only the lighter body receives the correction (both, for equal
masses). That is accurate when every relevant pair has a dominant mass (star-planet,
planet-moon), the hierarchical regime this package targets, but biased for comparable masses:
for an isolated equal-mass pair it overestimates the precession by about a third, independently
of `c`. (`exotides.plotting.plot_pn_comparison` measures the precession against the correct
two-body/Jacobi reference mass, so such a bias shows up in its plots rather than being hidden.)

`physics="pn"` also checks every interacting pair's mass ratio (`exotides.relativity.pn_pair_quality`)
and raises a `UserWarning` (naming the worst-quality pair) whenever that approximation is a poor fit,
for example a comparable-mass binary star, where "dominant mass" stops being a reasonable label for
either component. Silent for genuinely hierarchical mass ratios (star-planet, planet-moon, ...).

For comparable masses, `physics="eih"` integrates the full 1PN Einstein-Infeld-Hoffmann equations
instead (`eih_mincseries` in `src/exotides/relativity.py`, in the form used for the JPL ephemerides; Newhall, Standish &
Williams 1983). It treats every body consistently, including the cross terms between three or
more bodies, and recovers the total-mass precession rate for any mass ratio (ratio 0.9998 for an
equal-mass pair and 0.99995 for a 2.5:1 pair at `c = 400`, against 1.333 and 0.850 with
`physics="pn"`; `tests/physics/test_eih.py`). It takes the same `speed_of_light` argument and parameter
layout, but it is slower: it has many more terms. Its series generator is built automatically by
`exotides.generic.make_mincseries` (Features Guide §8) rather than written by hand, and runs
compiled when Numba is installed.

#### Oblate bodies (J2, J3, J4, ...)
`oblateness` makes any body of a template oblate, keyed by body index like `elements`
(`src/exotides/zonal.py`). Each oblate body has one or more zonal coefficients (`J2`, `J3`, `J4`, ...), an equatorial `radius`
and a spin axis fixed in the integration frame, given either as a vector (`"axis"`) or as the
inclination and node of its equator (`"i"`, `"lan"`, with the same convention as orbital
elements):
```python
t_hist, states, p_init, nodes = HierarchicalSystemTemplates.solve_nbody(
    "star_planet_moon", [1.0, 1.0e-3, 1.0e-8], elements=elements, tend=1.0, dt=0.01,
    oblateness={1: {"J2": 1.0e-2, "radius": 2.5e-4, "i": 0.1, "lan": 0.0}},
)
```
Higher harmonics are more keys of the same dictionary, e.g. for Jupiter `{"J2": 1.4697e-2, "J4":
-5.87e-4, "J6": 3.4e-5, "radius": R}`; only those given are computed. They matter close to the
body: the harmonic n falls as (R/r)^n. Harmonics that depend on the longitude (C22, ...) are not included,
and the averaged models of §14 only take J2.

Each oblate body acts on all the others, with the reaction on itself, so energy (including
`exotides.zonal.zonal_potential_energy`), linear momentum and the angular momentum along the spin axis
are conserved. The spin axes do not precess, and bulge-bulge terms are neglected. The nodal and
apsidal drifts match the first-order secular rates (`exotides.zonal.j2_secular_rates`) to about 0.1%,
and a 700 km sun-synchronous Earth orbit precesses at 360 degrees per year. The precession of a close
moon of Jupiter with J2, J4 and J6 matches the epicyclic frequencies to 1e-4, and the mean rates of
all the elements under J3, J4 and J5 match Lagrange's planetary equations (`tests/physics/test_zonal.py`).

`oblateness` combines with every `physics` choice: with `physics="pn"` or `"eih"` (and
`speed_of_light`), the zonal terms are added to the relativistic accelerations, neglecting cross terms
of order J_n (v/c)^2. The two precessions then add, and Mercury's perihelion advance with EIH gains
0.02795 arcsec per century from the solar J2 (2.2e-7), against 0.02797 from the analytic rate.
Like EIH, these series generators are built with `make_mincseries` (and run compiled with Numba).

### 5. Optional Numba Acceleration
When `numba` is installed, `nbody_mincseries` (the plain-Newtonian generator) transparently
dispatches to a JIT-compiled float64 core (`src/exotides/_fast_nbody.py`): bit-identical results,
and faster once warmed up. No code changes needed; falls back to the pure-Python core
automatically if `numba` isn't installed, or for arbitrary-precision (`gmpy2.mpfr`) runs.
There are two versions of that core, with the same results bit by bit: one takes the pairs of
bodies one after another and the other several at once (SIMD). The faster one for the number of
bodies is chosen automatically (the first with 2 or 3 bodies, up to 4 in Jacobi coordinates, §9);
`use_numba="scalar"` or `use_numba="vectorized"` picks it by hand, e.g. in `solve_nbody`.
The generators built by `make_mincseries` (EIH, `physics="pn"`, oblate bodies, user forces, any
ODE of §8) also run compiled in double precision: their recorded operation list is executed by a
Numba interpreter (`src/exotides/generic/_fast_tape.py`), compiled once for all problems, 60 to 75 times
faster than replaying it in Python (EIH). It has two versions too, chosen automatically or with the
same two names: one operation after another, or equal independent operations several at once, which
makes a whole EIH integration 1.8 times faster with 3 bodies, 3 with 5 and 4 with 8. The
hand-written Newtonian core remains 2 to 4 times faster than the generated one.

The speedup is not a flat number: it grows with the number of bodies `N`, since the
per-order force loop is O(N^2) (every pair) and Numba removes Python-level dispatch overhead
that matters proportionally less as that loop dominates. `tests/core/test_fast_nbody.py` measures
this directly rather than quoting one number from one small system; a representative run:

```
 N bodies   pairs    pure[s]   numba[s]   speedup
        2       1      0.006      0.002     2.86x
        3       3      0.016      0.002     8.81x
        4       6      0.033      0.002    13.48x
        6      15      0.071      0.004    18.10x
        8      28      0.136      0.006    24.32x
       10      45      0.220      0.007    29.63x
       12      66      0.297      0.009    32.41x
       16     120      0.539      0.015    35.09x
```

### 6. Event Detection (Collisions, Zero-Crossings, Extrema) and Output Times
Ported from the original C TIDES library's event-detection subsystem (`doubEVENTS.c`/
`mpfrEVENTS.c`). `TidesSolver.solve(..., events=[...])` watches
for zero-crossings of any scalar function of the state during integration, locating each crossing
by bisecting on the *dense Taylor polynomial already computed for the current adaptive step*, so
no re-integration or step shrinking is needed, the mechanism of the C library's
`dp_tides_find_zeros`. Each step is sampled at several interior points, and where the function
comes close to zero without changing sign its extremum is searched for, so that a grazing collision
(contact and separation within one step) is found too:
```python
from exotides.core import TidesSolver
from exotides.events import collision_event

solver = TidesSolver(mincseries_func=nbody_mincseries, nvar=len(v_init), npar=len(p_init))
events = [collision_event(body_i=0, body_j=1, radius_i=0.01, radius_j=0.005)]
t_hist, states = solver.solve(v_init, p_init, tini=0.0, tend=100.0, dt=0.1, events=events)

solver.last_events  # [{"time": ..., "state": ..., "name": "collision(body0, body1)", "terminal": True}]
```
`Event(function, kind="minimum")` (or `"maximum"`, `"extremum"`) fires at the extrema of the function
instead, the role of the C library's `dp_tides_find_extrema`; `closest_approach_event(i, j)` records
every closest approach of two bodies (the pericentres, for a planet), with their squared distance as
its `"value"`. The function must be smooth along the solution, so use a squared distance rather than
a distance.

In `"dd"` and `"mpfr"` runs event functions receive `gmpy2.mpfr` values, and the times are located
to the working precision (to 1e-13 in `float64`).

An event can be `terminal=True` (integration stops exactly at the crossing; this is the default,
appropriate for `collision_event`) or `terminal=False` (recorded in `last_events` without
stopping, e.g. to log periapsis passages or node crossings). Collisions are always terminal:
since a hierarchy template (see below) is a *fixed* tree topology, merging two bodies mid-run
would invalidate the structure the rest of the package assumes, so integration simply stops and
hands the exact contact time/state back to the caller to decide what to do next. See
[`docs/design-notes.md`](docs/design-notes.md) §3 for how this compares to other N-body codes'
collision handling.

The output can also be asked for at any list of times, in order, instead of every `dt`
(`dp_tides_list` in the C library), e.g. those of a set of observations:
```python
t_hist, states = solver.solve(v_init, p_init, tini=0.0, times=[0.13, 0.4, 2.71])
t_hist, states, p_init, nodes = HierarchicalSystemTemplates.solve_nbody("star_planet", masses, times=times)
```
Only those times are returned. They do not change the steps: each state is read from the Taylor
polynomial of the step that contains it.

### 7. Stepsize Controller Choice
`TidesSolver(stepsize_controller=...)` selects which step-size estimate `get_step` uses
(`src/exotides/core.py`). Both share every other ingredient (last-nonzero-coefficient search,
`[rmin, rmax]`-relative step clamping, safety factor), so the two isolate exactly this one
difference:
- `"original"` (default): Abad et al. (2012, Algorithm 924)'s own same-index pairing, where a
  coefficient at order *k* contributes `(TOL/|y^[k]|)^(1/k)`.
- `"pytides"`: the variant shipped as the default in the first public release. It pairs each
  retained coefficient with the tolerance exponent of the *next* order, which amounts to the
  `"original"` estimate evaluated at a looser, order-dependent effective tolerance
  `TOL^(q/(q+1))`.

At the same requested tolerance, `"pytides"` uses about 20% fewer Taylor-coefficient evaluations
but returns errors about ten times larger, and both controllers lie on the same cost-vs-error
curve (work-precision comparison on a Kepler orbit with `e=0.9` and on a hierarchical triple). The
choice is therefore a trade-off, not an improvement. `"pytides"` also honours the requested
tolerance less literally: in long integrations of hierarchical systems with a short inner period,
its larger local errors can accumulate into a spurious instability that `"original"` does not
show, which is why `"original"` is the default. To trade accuracy for speed, prefer a looser
tolerance with `"original"`. `solver.last_run_stats` (set after every `solve()` call) exposes
`accepted_steps`/`rejected_steps`/`mean_order`/`coefficient_evals` for building this kind of
comparison yourself.

`stepsize_controller` is also available through `HierarchicalSystemTemplates.solve_nbody`/
`solve_hierarchy`/`make_nbody_solver` (passed straight through to the `TidesSolver` they build),
not just the bare `TidesSolver` constructor.

### 8. Arbitrary ODEs (generic right-hand sides)
Besides the hand-written N-body generator, `exotides.generic.make_mincseries` builds the Taylor
series generator of *any* ODE system written as an ordinary Python function, playing the role that
MathTIDES plays for the original TIDES. The function is traced once: every arithmetic operation and
elementary function it applies (`+ - * / **`, `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, from
`exotides.generic.tracing` or NumPy) is recorded, and the generated series function replays that sequence at
every Taylor order with the recurrences of `core.py`:
```python
from exotides.core import TidesSolver
from exotides.generic import make_mincseries
from exotides.generic.tracing import sin

def pendulum(t, y, p):
    theta, omega = y
    return [omega, -p[0] * sin(theta)]

f = make_mincseries(pendulum, nvar=2, npar=1)
solver = TidesSolver(mincseries_func=f, nvar=2, npar=1, tolrel=1e-15, tolabs=1e-15)
t_hist, states = solver.solve([2.5, 0.0], [1.0], tini=0.0, tend=20.0, dt=0.5)
```
It works in double and arbitrary precision. The right-hand side must be a fixed sequence of
operations: anything that needs a value (`if`, comparisons, `abs`, `min`/`max`) raises `TypeError`.

**This is the recommended way to set up any new problem.** Writing a series generator by hand
(the recurrences order by order, as in `tests/helpers/reference_problems.py`, which translates the
Kepler and Lorenz examples of the C TIDES) gives no speed advantage; those hand-written versions
are kept in the tests only as independent references. With Numba installed, the generated
generator runs compiled in double precision (§5). `tests/core/test_generic.py`
integrates about a dozen systems this way: closed-form cases (forced oscillator, logistic and Riccati
equations), conserved quantities (pendulum, Lotka-Volterra, free rigid body, restricted three-body
problem) and the C TIDES examples.

The N-body problem is a particular case (`tests/core/test_generic.py` writes it as a plain Python
function and reproduces `nbody_mincseries` to round-off). Both run at about the same speed in pure
Python; compiled, the hand-written `nbody_mincseries` is up to twice as fast and remains the
default for plain Newtonian gravity (see `docs/design-notes.md` §4).

### 9. Order, Error Control and Jacobi Coordinates
- **Order rule.** `TidesSolver(order_rule="jorba-zou")` (the default) takes the order
  p = ceil(-ln(tol)/2 + 1) of Jorba & Zou (2005): 15 at `tol = 1e-12`, 20 at `1e-16`.
  `order_rule="tides"` keeps the rule of the C TIDES (`-log10(tol)/2 + nordinc`). At equal error,
  the Jorba-Zou order takes 2-3 times fewer steps and 1.6-2.6 times less time with Numba; at the
  same tolerance it can return a larger error, so compare at equal error. `maxord` is now 40.
- **Compensated summation.** The state update is a Kahan sum (`compensated_summation=True`,
  default), which halves the round-off of long double-precision integrations (Kepler orbit over
  300 periods: energy error growing as t^(1/2), Brouwer's law, with half the amplitude).
- **Error groups.** `TidesSolver(error_groups=[[...], ...])` gives each group of variables its own
  tolerance and step proposal (the smallest step wins); `exotides.core.vector_error_groups(nvar)`
  makes one group per 3-vector. Useful when variables of very different sizes share a state.
- **Jacobi coordinates.** `solve_nbody(..., coordinates="jacobi")` integrates the barycentre and
  the relative vector of every orbit of the hierarchy (`exotides.jacobi.JacobiTransform`), one
  error group per vector, and returns barycentric states as usual (also at arbitrary precision
  through `solve_hierarchy`). A tight inner orbit is then integrated on its own scale instead of as
  the difference of two large barycentric vectors: in a triple with an inner binary 800 times faster
  than the outer orbit, the energy error at `tol = 1e-15` drops 20 times, and a barycentre offset
  from the origin no longer causes a linear drift of the energy. It works with every `physics`,
  `oblateness` and `forces` (`exotides.forces.make_nbody_mincseries(..., orbits=...)`): with the
  inner companion of that triple oblate the energy error drops 40 times, and after integrating
  forwards and backwards the inner orbit returns 13-70 times closer to its start (Newtonian, J2,
  "pn", "eih"). It is not faster: the fastest orbit sets the step in both coordinates, and the
  steps and their cost are about the same (within 10%, 25% for the traced Newtonian generator); at
  `tol = 1e-12`, where truncation dominates, the two are equivalent.

### 10. User Forces
`exotides.forces.Force(function, params)` adds any acceleration to the N-body equations, through
`forces=[...]` in `solve_nbody`/`solve_hierarchy`/`make_nbody_solver`, combined with any `physics`
and `oblateness`. The function receives the time, positions, velocities, G m of every body and its
own parameters (read from `p_init`, so they can change between runs without re-tracing), and
returns one acceleration per body:
```python
from exotides.forces import Force

def drag(t, pos, vel, mu, q):          # linear drag of body 1 relative to body 0
    a = [[0.0, 0.0, 0.0] for _ in pos]
    a[1] = [-q[0] * (vel[1][c] - vel[0][c]) for c in range(3)]
    return a

t, states, p, nodes = HierarchicalSystemTemplates.solve_nbody(
    "star_planet", masses, forces=[Force(drag, params=[1e-4])], tend=100.0, dt=1.0)
```
The bodies are in the order of the template, that of `masses`, `elements` and `oblateness`, and so are
the states, `p_init` and `nodes` returned.
It is traced like any right-hand side of §8 (`exotides.forces.linear_drag` is a ready-made
example) and runs compiled with Numba.

`exotides.forces.lense_thirring(body, spin, speed_of_light)` is a ready-made force with the
frame-dragging (leading spin-orbit) terms of a rotating body, to complete `physics="eih"`, which is
for non-rotating bodies. `spin` is the angular momentum per unit mass, `k R^2 omega` along the
rotation axis (with `k` the moment of inertia over `m R^2`), fixed during the integration:
```python
from exotides.forces import lense_thirring

t, states, p, nodes = HierarchicalSystemTemplates.solve_nbody(
    "star_planet", masses, physics="eih", speed_of_light=c,
    forces=[lense_thirring(0, (0.0, 0.0, k * R**2 * omega), c)], tend=100.0, dt=1.0)
```

### 11. Variational Equations and Chaos Indicators
`exotides.analysis.variational.VariationalSystem(rhs, nvar, npar, n_tangent)` integrates a system together
with its variational equations, differentiated automatically while tracing (forward mode), and the
MEGNO integral. The result gives the MEGNO `<Y>` (-> 2 on regular orbits, ~ lambda t / 2 on chaotic
ones, 0 for an isochronous oscillator), the fast Lyapunov indicator, the largest Lyapunov exponent
and, with several tangent vectors renormalised by QR (Benettin et al.), the Lyapunov spectrum:
```python
from exotides.analysis.variational import VariationalSystem

vs = VariationalSystem.nbody(3)              # N-body equations, any physics/oblate/forces
r = vs.integrate(v_init, p_init, 0.0, 1e3, 1.0, tolrel=1e-13, tolabs=1e-13)
r.mean_megno[-1], r.mlce[-1], r.fli[-1]

# or with the arguments of solve_nbody:
vs, v_init, p_init = VariationalSystem.from_template("star_planet_moon", masses, physics="eih", speed_of_light=c)
```
`precision="dd"` or `"mpfr"`, in `integrate` or in `from_template`, does the whole calculation in high
precision (§13). The indicators do not need it to tell regular from chaotic; it serves to follow a
chaotic orbit for longer, or to use the tangent vectors as derivatives of the solution. With
`tend < tini` it integrates backwards and the indicators are those of the reversed flow.

Tests: Henon-Heiles regular (`<Y>` = 1.96) and chaotic (lambda = 0.11) orbits; the Lorenz spectrum
(0.903, 0.003, -14.57), whose sum equals the trace of the Jacobian, -13.6667, to 1e-12.

### 12. Very Eccentric Binaries and Close Approaches
`exotides.integrators.close_approach.CloseApproachIntegrator(transform, ...)` integrates a hierarchy in
Jacobi coordinates (§9) and regularises a binary at the bottom of the tree while it is very
eccentric: when its osculating eccentricity rises through `e_enter` (0.9 by default; located
exactly by an event) the pair is regularised until it falls through `e_leave` (0.85), and the
integration goes back to Jacobi coordinates (or straight to another binary that was waiting above
`e_enter`: one pair is regularised at a time). Every mode is a `TidesSolver` integration; only the
variables change, so a switch costs only the change of variables, and the outputs stay on the
requested grid. The regularised mode depends on the physics:

- Newtonian gravity: Kustaanheimo-Stiefel regularisation of the pair (relative vector from a
  4-vector u, dt = r ds, the Kepler energy of the pair as a variable), the other bodies in
  barycentric coordinates;
- 1PN (`physics="pn"` or `"eih"`), oblate bodies or user forces: a Sundman time transformation
  dt = r^(3/2) ds driven by the pair, in the same Jacobi coordinates.

```python
from exotides import CloseApproachIntegrator

integrator = CloseApproachIntegrator.from_tree(masses, ((0, 1), 2), tolrel=1e-14, tolabs=1e-14)
t, states = integrator.integrate(v_init, 0.0, tend, dt)     # barycentric states, as v_init
integrator.method, integrator.switches, integrator.last_run_stats
```

In Cartesian coordinates every pericentre passage costs many short steps and the round-off grows
like 1/(1 - e). Inner binary a = 1 (masses 1 and 0.5), third body of mass 1 at a = 10, 100 inner
periods, tolerance 1e-14, relative energy error and steps:

| e       | Jacobi            | Sundman (Jacobi) | KS               |
|---------|-------------------|------------------|------------------|
| 0.5     | 8.7e-14 (3207)    | 2.0e-14 (1492)   | 7.1e-15 (814)    |
| 0.9     | 7.4e-13 (6264)    | 6.5e-14 (2137)   | 5.4e-15 (840)    |
| 0.999   | 4.8e-12 (13560)   | 9.0e-12 (3282)   | 1.6e-15 (856)    |
| 0.99999 | 4.0e-10 (15980)   | 9.8e-11 (3591)   | 4.4e-15 (857)    |

(1.6e-5 in barycentric coordinates at e = 0.99999.) Regularising pays from moderate
eccentricities on, hence the low default thresholds. In a ZLK cycle reaching 1 - e = 2.6e-3 the
energy is kept to 1.4e-13 (5.1e-13 with thresholds 0.99/0.98, 1.1e-12 in Jacobi coordinates
throughout); with an oblate body and e = 0.95, the Sundman mode keeps it to 2.2e-13 in 2330 steps
(7.7e-13 in 7293 steps in Jacobi coordinates). One pair is regularised at a time, and close
encounters between bodies of different branches of the tree are not watched.

Its building blocks can be used on their own. `exotides.integrators.close_approach.TimeTransformedSystem`
integrates any system in the fictitious time s of dt = g(y) ds, with `g = r_ij**alpha` for one
pair or `g = 1/U` for the whole N-body system (`TimeTransformedSystem.nbody`), and returns states
at the requested physical times; it is a time transformation, not a regularisation, so the
equations are still singular at a collision. `exotides.integrators.close_approach.KSRegularizedSystem(n_bodies, pair=(i, j))`
regularises one fixed pair for the whole run, in barycentric coordinates; its equations are
regular at r = 0, so a head-on collision orbit is followed through the collision and back. A
Kepler orbit with e = 0.9999 closes after 20 periods to 5e-15 in 90 steps (8e-10 in 3465 steps in
physical time).

### 13. Double-Double Arithmetic
`TidesSolver(..., precision="dd")` integrates in double-double arithmetic (an unevaluated sum of two
doubles, ~32 digits). The Taylor coefficients are compiled with Numba; the order, the step, the
output and the events (§6) are those of every other precision. It takes the same steps as a 128-bit
`gmpy2` integration and agrees with it to ~1e-29, about 30 times faster. A Kepler orbit closes
after ten periods to 2e-30.
```python
from exotides import TidesSolver, collision_event, nbody_mincseries, solve_dd

solver = TidesSolver(nbody_mincseries, nvar=len(v_init), npar=len(p_init),
                     tolrel=1e-30, tolabs=1e-30, maxord=60, precision="dd")
t, states = solver.solve(v_init, p_init, tini=0, tend=20, dt=1, events=[collision_event(0, 1, 0.01, 0.005)])

t, states = solve_dd(nbody_mincseries, v_init, p_init, tend=20, dt=1)   # the same tolerances, in one call
```
It accepts the N-body generators of the package and any right-hand side traced by `make_mincseries`
(§8) or `make_nbody_mincseries` (1PN, J2, user forces, Jacobi coordinates) made of `+ - * /` and
integer or half-integer powers; `defect_error_control` is not available. Floats are read as the
decimals they print as. From a hierarchy template, pass `precision="dd"` (§1). Results are
`gmpy2.mpfr` arrays. `compute_energy`, `vector_norm`, `JacobiTransform` and the figures work at the
precision of the states they are given; for your own operations with them set
`gmpy2.get_context().precision` to 128 or more first, since `gmpy2` rounds every operation to its
context (53 bits by default).

### 14. Averaged Hierarchies
`SecularHierarchy` integrates the equations of a hierarchical system averaged over all its orbits, for
the angular-momentum and eccentricity vectors of each one: evolution over thousands of orbits takes a
few dozen steps. It takes any tree of N bodies, or a template with the arguments of `solve_nbody`:
```python
from exotides import SecularHierarchy

model, y0, p = SecularHierarchy.from_template("binary_p_planet_moon", masses, elements, c=None, oblateness=None)
t, states = model.integrate(y0, p, tini=0, tend=1e5, dt=100)
model.orbits                      # which bodies each orbit joins, innermost first
model.elements(states[-1])        # (e, i, omega, Omega) of every orbit

model = SecularHierarchy(((0, 1), (2, 3)))                        # two binaries around each other
p = SecularHierarchy.params(masses, [a1, a2, a3])
y0 = SecularHierarchy.state((e1, i1, w1, O1), (e2, i2, w2, O2), (e3, i3, w3, O3))
```
The Hamiltonian has the quadrupole and octupole terms of every pair of nested orbits, the
octupole-order term that couples three nested orbits (four bodies or more), the 1PN precession of
every orbit (`c`) and the J2 of oblate bodies with fixed spin axes (`oblateness`, §4). The derivation
is in the docstring of `exotides/analysis/secular.py`. The equations of motion follow from the
Hamiltonian (Milankovitch equations, gradients by automatic differentiation), so energy, total
angular momentum and the vector constraints are kept to round-off.

`SecularTriple(...)`, with `params(masses, a1, a2)` and `state(inner, outer)`, is the case of three
bodies. `SinglyAveragedTriple` averages a triple over its inner orbit only and integrates the outer
one, which keeps the terms that depend on the outer phase, such as the evection of a moon.

Checks: every averaged term against numerical quadrature, for trees of three to five bodies; a 3+1
chain and a 2+2 quadruple against the direct integration (the vectors of the orbits change by more
than 1 and differ by 0.014 rms at most, in 20-26 steps against 80 000-110 000); the test-particle
e_max = sqrt(1 - 5/3 cos^2 i0); the quenching of a ZLK cycle by J2 (e_max 0.18 against 0.17, 0.84
without J2); and the evection amplitude of a moon (singly averaged 0.00638 against 0.00642 from the
direct integration, doubly averaged 0.00038).

`integrate` warns when the solution leaves the validity of the model: orbits that are not
hierarchical enough, an orbit that changes too fast to be averaged over an outer one or over its own
period (typically at the eccentricity maxima), or a pericentre inside an oblate body.
`model.validity(states, p)` returns those measures and `VALIDITY_LIMITS` their limits, calibrated
against direct integrations of triples. Mean-motion resonances are not described: planets on
neighbouring orbits need the full N-body integration.

### 15. Parallel Ensembles
`exotides.analysis.ensemble.solve_hierarchy_ensemble(cases, key=..., **common)` runs one `solve_hierarchy`
per case (a dict of masses, elements, ...) in worker processes, returning the results, or the value
of a `summary` function evaluated in the worker, in order; `run_ensemble(function, tasks)` does the
same for any module-level function, and `megno_ensemble(cases, key=..., tend=..., dt=...)` returns the
final mean MEGNO of each case, for stability maps. All three accept `progress=f`, called as
`f(done, total)` while they run, and `on_error="return"`, which puts the exception of a failed case in
its place in the list instead of stopping the sweep (one warning at the end says how many failed and
why); the error printed says which case it was.

A sweep of 16 star-planet-moon integrations runs 2.6 times
faster with 4 processes and 4.5 times faster with 16 on a 16-thread machine; results are identical
to sequential runs in float64 and in `precision="dd"`. Worker processes do not inherit the precision set
in `gmpy2`, so sweeps in `mpfr` with more than one process raise an error: use `"dd"`, about 20 times
faster at the same tolerance, or `processes=1`.

### 16. Figures of the Results
`exotides.plotting` draws the output of the sections above. Each function takes a file key, a title and
results already computed, saves a PNG under `figures/` and returns its path:

| Function | Shows |
|---|---|
| `plot_chaos_indicators` | mean MEGNO and finite-time Lyapunov exponent of one or several orbits (§11) |
| `plot_stability_map` | an indicator over two parameters, from the list `megno_ensemble` returns (§15) |
| `plot_secular_evolution` | eccentricity and mutual inclination, averaged and/or N-body (§14) |
| `plot_energy_error` | relative energy error of several runs: coordinates, integrators, precisions (§9, §13) |
| `plot_close_approach` | 1 - e of a binary and when it was regularised (§12) |

```python
from exotides.plotting import plot_chaos_indicators, plot_stability_map

plot_chaos_indicators("orbits", "Two orbits", {"regular": result_1, "chaotic": result_2})
plot_stability_map("map", "Two planets", axes, eccentricities, megno,      # one case per pair, axes fastest
                   x_label="semi-major axis", y_label="eccentricity")
```

---

## Hierarchy Template Catalog

Instead of building every `HierarchicalSystem` by hand, `src/exotides/hierarchy.py` ships a
catalog of 22 semantic, ready-to-use templates (`HierarchicalSystemTemplates`), from a
single star up to 5-body systems (at most 3 stars, 2 planets, 1 moon). Each template
is a fixed tree shape (who orbits whom), so you only supply masses and Keplerian
elements:

```python
from exotides.hierarchy import HierarchicalSystemTemplates

masses = [1.0, 1.0e-4, 1.0e-6]  # Star, Planet, Moon
elements = HierarchicalSystemTemplates.default_elements("star_planet_moon", masses=masses)
t_hist, states, p_init, nodes = HierarchicalSystemTemplates.solve_nbody(
    "star_planet_moon", masses, elements=elements, tend=13.0, dt=0.02,
)
```

The templates are only examples of the general construction: for a hierarchy outside the
catalog (for example a 2+2 quadruple), build it directly with `HierarchicalSystem` (Features
Guide §3).

Planets are marked **S** (circumstellar, orbits one star) or **P** (circumbinary,
orbits a binary's barycenter). The label is used to validate a template and to choose its
default elements; the construction itself decides which bodies an orbit encloses from the
semi-major axes alone, so explicitly supplied elements must match the label (an S-type planet
inside the binary's orbit, a P-type planet outside it). Below, each key's diagram is a schematic (not to
scale, semi-major axes are log-compressed for legibility) where dot size encodes
relative mass and distance from its parent encodes relative orbital separation:
<span style="color:#e8a33d">●</span> star, <span style="color:#4C78A8">●</span> planet,
<span style="color:#8a8a8a">●</span> moon. The dashed connector for each body doesn't
necessarily run to its parent's own dot; it runs to the mass-weighted **barycenter**
(marked "+") of everything interior to that body's orbit, which can combine the parent,
closer siblings and, where their orbits are tighter, the parent's own ancestors
(see the note below). These diagrams were generated by feeding those compressed
semi-major axes into `HierarchicalSystem` itself, so they show what the construction
does rather than a separately maintained illustration:

### single_star
One isolated central star.

![single_star](figures/hierarchy_diagrams/single_star.png)

### star_planet
A planet orbiting a single star.

![star_planet](figures/hierarchy_diagrams/star_planet.png)

### star_planet_moon
A planet orbits the star and one moon orbits the planet.

![star_planet_moon](figures/hierarchy_diagrams/star_planet_moon.png)

### star_two_planets
Two planets orbit a single star at different separations, for studying
planet-planet gravitational interactions without a stellar companion.

![star_two_planets](figures/hierarchy_diagrams/star_two_planets.png)

### star_two_planets_inner_moon
Two planets orbit a single star; a moon orbits the inner planet.

![star_two_planets_inner_moon](figures/hierarchy_diagrams/star_two_planets_inner_moon.png)

### star_two_planets_outer_moon
Two planets orbit a single star; a moon orbits the outer planet.

![star_two_planets_outer_moon](figures/hierarchy_diagrams/star_two_planets_outer_moon.png)

### binary_star
Two stars in a hierarchical binary.

![binary_star](figures/hierarchy_diagrams/binary_star.png)

### binary_s_planet_primary
A planet orbits one component of a binary star (S-type, around the primary).

![binary_s_planet_primary](figures/hierarchy_diagrams/binary_s_planet_primary.png)

### binary_s_planet_secondary
A planet orbits the secondary component of a binary star (S-type).

![binary_s_planet_secondary](figures/hierarchy_diagrams/binary_s_planet_secondary.png)

### binary_p_planet
A circumbinary planet orbits the binary barycenter (P-type).

![binary_p_planet](figures/hierarchy_diagrams/binary_p_planet.png)

### binary_s_planet_moon
An S-type planet in a binary star has one moon.

![binary_s_planet_moon](figures/hierarchy_diagrams/binary_s_planet_moon.png)

### binary_p_planet_moon
A circumbinary planet has one moon.

![binary_p_planet_moon](figures/hierarchy_diagrams/binary_p_planet_moon.png)

### binary_two_s_planets
Each stellar component has one S-type planet.

![binary_two_s_planets](figures/hierarchy_diagrams/binary_two_s_planets.png)

### binary_two_s_planets_one_moon
Each star has one S-type planet; one planet has a moon.

![binary_two_s_planets_one_moon](figures/hierarchy_diagrams/binary_two_s_planets_one_moon.png)

### binary_two_s_planets_same_star
Both planets orbit component A at different separations, for studying
planet-planet gravitational interactions within one star's Hill sphere.

![binary_two_s_planets_same_star](figures/hierarchy_diagrams/binary_two_s_planets_same_star.png)

### binary_two_p_planets
Two circumbinary planets orbit the binary barycenter at different
distances, for studying planet-planet gravitational interactions between
P-type orbits.

![binary_two_p_planets](figures/hierarchy_diagrams/binary_two_p_planets.png)

### triple_star_flat
Two stellar companions are declared around the primary star; the wider one orbits the
barycenter of the primary and the closer companion (see the note below).

![triple_star_flat](figures/hierarchy_diagrams/triple_star_flat.png)

### triple_star_chain
A close stellar binary is orbited hierarchically by a third star.

![triple_star_chain](figures/hierarchy_diagrams/triple_star_chain.png)

### triple_star_s_planet
A nested triple-star system with one planet orbiting one component.

![triple_star_s_planet](figures/hierarchy_diagrams/triple_star_s_planet.png)

### triple_star_s_planet_c
A nested triple-star system with one planet orbiting the outer stellar
component, Star C.

![triple_star_s_planet_c](figures/hierarchy_diagrams/triple_star_s_planet_c.png)

### triple_star_s_planet_moon
A planet orbiting one stellar component has one moon.

![triple_star_s_planet_moon](figures/hierarchy_diagrams/triple_star_s_planet_moon.png)

### triple_star_two_s_planets
Two planets orbit two different stellar components.

![triple_star_two_s_planets](figures/hierarchy_diagrams/triple_star_two_s_planets.png)

> **Hierarchy convention.** `HierarchicalSystem._build_subsystems()` turns the
> parent-child description into a binary tree of nested subsystems, processing the
> orbits in ascending semi-major axis. The orbit of a body with semi-major axis *a*
> encloses every body connected to its parent through orbits with semi-major axes
> smaller than *a*; anything wider is an external perturber. A body's elements then
> describe the relative orbit of two barycenters: that of its own subsystem (the body
> plus anything bound to it on tighter orbits) around that of everything interior to its
> orbit, with `mu = G * (M_inner + M_outer)`. So in `binary_s_planet_primary`, Star B
> orbits the barycenter of Star A and Planet A, while Planet A's own orbit ignores the
> far-away Star B. In `triple_star_chain`, Star C orbits the barycenter of Star A and
> Star B combined, not Star B alone, which is why the diagrams above can use equal-mass
> twins for the inner pair. And in a 2+2 quadruple (not in the catalog), the outer orbit
> joins the barycenters of the two binaries. The construction is exact for any masses and
> barycentric by construction. To measure a body's *osculating* elements or PN precession
> against the same multi-body reference, `src/exotides/plotting.py`'s
> `plot_orbital_elements`/`plot_pn_comparison` accept a list of reference bodies
> (`parent_idx`).

---

## Running the Verification Suite

### With pytest (fastest way to check everything passes)

Requires the package installed with the `test` extra (`pip install -e ".[test]"` from
`pyTIDES/`, see Getting Started above). Then, from `pyTIDES/`:

```bash
py -m pytest
```

(`pytest` alone also works if the command is on your `PATH`.) This discovers and runs every
test under `tests/` and prints a pass/fail summary, with no arguments and no need to name
individual files. It's the quickest way to confirm the whole verification suite still
passes, e.g. after a change. It does **not** generate any plots/animations: every test defaults
to skipping figure output under pytest for speed (see the next section to actually produce them).

Add `--cov=exotides --cov-report=term-missing` to also print a coverage report (requires
`pytest-cov`, included in the `test` extra).

### Running scripts directly (also generates plots/animations)

Requires the package installed first (`pip install -e .` from `pyTIDES/`, see Getting Started
above). The scripts import `exotides` as a regular installed package. Each script under
`pyTIDES/tests/` is also runnable directly, from any directory (each puts `tests/` on `sys.path`
for the shared `tests/helpers` package), and this time prints/asserts its own verification
results *and* saves the plots/animations to `figures/`:

```bash
python tests/core/test_kepler.py                  # Kepler two-body orbit vs. the C reference solution
python tests/core/test_lorenz.py                  # Lorenz chaotic system vs. the C reference solution
python tests/hierarchy/test_hierarchy.py          # Every catalog template: trajectory plot (2D/3D) + orbital elements
python tests/hierarchy/test_exoplanet_systems.py  # Real multi-star exoplanet systems (51 Peg b, Sun-Earth-Moon, ...)
python tests/hierarchy/test_kozai_nbody.py        # Kozai-Lidov eccentricity/inclination oscillation
python tests/physics/test_relativity.py           # 1PN correction vs. the analytic GR precession formula
python tests/core/test_fast_nbody.py              # Numba path vs. pure-Python core: correctness + speedup scaling with N bodies
python tests/core/test_events.py                  # Zero-crossing/collision event detection (terminal & non-terminal)
python tests/core/test_event_extrema.py           # Extrema as events: pericentres, closest approaches
python tests/core/test_output_times.py            # Output at given times
python tests/core/test_lagrange_three_body.py     # Lagrange's equilateral solution, at 200-bit precision
python tests/core/test_pythagorean_three_body.py  # Pythagorean three-body problem (non-hierarchical)
python tests/core/test_generic.py                 # Generic right-hand sides: closed forms, invariants, C TIDES examples, N-body, mpfr
python tests/physics/test_eih.py                  # Full 1PN (EIH): comparable masses, three bodies, Sun-Mercury
python tests/physics/test_zonal.py                # Oblate bodies: J2 and higher harmonics, conservation, secular rates, sun-synchronous orbit, J2 + 1PN
```

`test_kepler.py`/`test_lorenz.py` also accept an `mpfr` argument to run in
arbitrary precision instead of double: `python tests/core/test_kepler.py mpfr`.

### Outputs
Plots and animations are saved to `pyTIDES/figures/` (created automatically).

---

## Design Notes & Related Work

[`docs/design-notes.md`](docs/design-notes.md) collects everything that doesn't belong in this
README: the TIDES method's lineage (the original C/Fortran/Mathematica implementation, why no
official Python port exists), a precise, code-level accounting of what "not general-purpose"
means here, comparisons to other Taylor-series/N-body codes (heyoka, REBOUND, `kozai` and SecularMultiple),
and, in its final section, two concrete future-work directions given the genericity of
`TidesSolver`: supplying `kozai`-style secularly-averaged (orbit-averaged) equations as an
alternative right-hand side, and adding dissipative tidal forces and evolving spins to the
present force model (the mechanism this package's own Kozai-Lidov test problem currently lacks, which
is why it drives all the way to a terminal collision instead of an arrested cycle).

---

## References

- Abad, A., Barrio, R., Blesa, F., & Rodríguez, M. (2012). "Algorithm 924: TIDES, a Taylor
  Series Integrator for Differential EquationS." *ACM Transactions on Mathematical
  Software*, 39(1), Article 5. This is the method this package reimplements in pure Python;
  see [`docs/design-notes.md`](docs/design-notes.md) for why no official Python port of the
  original C/Fortran/Mathematica TIDES exists.

See [`docs/design-notes.md`](docs/design-notes.md) for further references (REBOUND, heyoka,
`kozai`, SecularMultiple, Omnisode/`sode`) used in the comparisons there.

---

## License

This package (`exotides`/pyTIDES) is released under the
[GNU General Public License v3.0 or later](LICENSE) (GPLv3-or-later),
matching the license of the original TIDES project it derives from.

`exotides/core.py` (the Taylor Series Method core) and `exotides/events.py`
(the event-detection subsystem) are Python ports of the corresponding parts
of the original C TIDES library and retain the original copyright notice of
Abad, Barrio, Blesa & Rodríguez (Grupo de Mecánica Espacial, University of
Zaragoza) alongside a notice covering the Python port and subsequent
modifications. The rest of the package (the hierarchy builder and template
catalog, the relativistic and zonal terms, the generic series generator,
the Numba-accelerated path, plotting, and
everything else new in this project) is original work released under the
same license as part of the combined distribution.

See [CHANGELOG.md](CHANGELOG.md) for release notes.