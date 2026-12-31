# Design notes: lineage, comparisons, and honest limitations

This document collects the context that doesn't fit in the README: where pyTIDES sits
relative to the literature and to other N-body/Taylor-integration codes, what's genuinely
novel about it versus what's a straightforward reimplementation, and where the "not
general-purpose" framing in the README needs a more precise reading of the actual code.

---

## 1. Lineage: the TIDES method itself

The Taylor-series method implemented in `src/exotides/core.py` (`mul_mc`, `div_mc`, `pow_mc_c`,
`exp_mc`, `log_mc`, `sin_mc`, `cos_mc`, and the `TidesSolver` variable-order/variable-step
driver) is not original to this package. It reimplements, in pure Python, the algorithm
described in:

> A. Abad, R. Barrio, F. Blesa, M. Rodríguez, "Algorithm 924: TIDES, a Taylor Series
> Integrator for Differential EquationS", *ACM Transactions on Mathematical Software*,
> 39(1), 2012.

The original TIDES (GME group, Universidad de Zaragoza) ships as a **C/Fortran library**
(`libTIDES`) plus a **Mathematica** preprocessor
(`MathTIDES`) that generates the C/Fortran code. There is no official Python
implementation or binding — checked directly against the project's SourceForge page
(gme.unizar.es/software/tides), which lists only those two interfaces. The closest
adjacent project by lineage, **Omnisode/sode** (Ruby, generates C/C++/Ruby/Maxima/Maple
from `.ode` files, tracing back to Y. F. Chang and George Corliss's Taylor-series work of
the 1970s–80s, predating TIDES), attempted Python support around 2014 and abandoned it.

**So: `pyTIDES` is a genuine from-scratch Python port of the method, not a wrapper around
`libTIDES`.** That's worth stating plainly because it's easy to assume a "Python bindings for
an existing C library" story where none exists.

What the port covers is the integrator: the recurrences, the order and step rules, defect control,
dense output (on a grid or at given times), events (zeros and extrema) and, in the place of
MathTIDES, a generator that traces Python functions. Not covered: partial derivatives of the
solution with respect to initial conditions and parameters (the original computes them to any order;
the variational equations of `exotides.analysis.variational` give the first-order derivatives with
respect to the initial state), the inverse trigonometric and the hyperbolic functions in right-hand
sides, the construction of the equations from a potential, a Hamiltonian or an equation of order n,
and the generation of C or Fortran code.

The installable package itself is named `exotides` (`import exotides`), not `pytides` --
`pytides` is already a real, unrelated PyPI package for ocean tidal-harmonic analysis and
prediction (sam-cox/pytides), so using it here would collide with an existing project despite
the different domain. `exotides` keeps the project's own name, **pyTIDES**, as the
human-facing name (this repo, the README title) while the Python import name signals what
the package was originally built *for* -- hierarchical **exo**planet systems; its scope has
since widened to small-N gravitational systems in general -- rather than reusing the
already-taken generic name.

---

## 2. Comparison to heyoka (Biscani & Izzo)

[heyoka](https://github.com/bluescarni/heyoka) / `heyoka.py`, introduced in Biscani, F., &
Izzo, D. (2021), "Revisiting high-order Taylor methods for astrodynamics and celestial
mechanics," *Monthly Notices of the Royal Astronomical Society*, 504(2), 2614-2628, is the
closest thing to a modern equivalent, and the similarities go deeper than "also Taylor
series":

- **Event detection is conceptually the same mechanism.** heyoka's terminal/non-terminal
  event distinction and its root-finding on the Taylor coefficients already computed for
  the current step (via dense output) -- described in detail in Biscani, F., & Izzo, D.
  (2022), "Reliable event detection for Taylor methods in astrodynamics," *MNRAS*, 513(4),
  4833-4844 -- is the same idea as `src/exotides/events.py` + `TidesSolver.solve`'s
  `find_event_crossings` (an inner function of `solve` in `src/exotides/core.py`), which
  itself ports the original C library's `dp_tides_find_zeros`.
- **Arbitrary precision**: heyoka uses `mp++`'s `mppp::real`; pyTIDES uses `gmpy2.mpfr`.
  Same goal (runtime-configurable precision), different backend library.
- **Performance**: heyoka JIT-compiles a *symbolic, problem-specific* computational graph
  via LLVM — every product/quotient/power in the Taylor recurrence for *that exact system*
  gets fused and optimized as one specialized function, plus a SIMD "batch mode" that
  integrates many instances of the same system at once. pyTIDES's Numba path
  (`src/exotides/_fast_nbody.py`) JIT-compiles a *generic* N-body loop (works for any N, any
  masses) — real speedup over the pure-Python core, but not the same class of
  specialization. `exotides.generic.make_mincseries` (used for the EIH equations, oblate
  bodies and user forces) records a problem-specific operation list, as heyoka does, and
  executes it with a Numba interpreter compiled once for every problem
  (`src/exotides/generic/_fast_tape.py`): 60-75 times faster than replaying it in Python, and several
  times more when equal operations can be grouped and processed at once (SIMD), but still an
  interpreter, 2 to 4 times slower than the hand-written Newtonian core, not fused machine code
  for one system. Ensembles run on worker processes
  (`exotides.analysis.ensemble`), not in heyoka's SIMD batch mode. heyoka should be expected to win
  on raw throughput.
- **Orbital elements are *not* as convenient in the heyoka ecosystem.** heyoka's `model` module
  has ready-made equations and models (`nbody()`, `fixed_centres()`, the Earth's gravity field and
  orientation, geodetic coordinates, ...), and `kepE()` inverts Kepler's equation, but
  Keplerian ↔ Cartesian conversion lives in a *separate*
  sibling package by the same authors, **pykep** (`par2ic`/`ic2par`), and neither package
  has anything resembling `exotides.orbital.HierarchicalSystem`: assembling a barycentric,
  Jacobi-ordered multi-body state from a tree of orbital elements would have to be
  hand-written on top of pykep's single-orbit conversion. In pyTIDES it's
  `sys.add_body(...)` + `sys.generate()`.
- **No semantic hierarchy catalog.** heyoka is a general-purpose ODE/astrodynamics
  integrator; it has no analogue of `HierarchicalSystemTemplates` (named S-type/P-type
  configurations, Jacobi-ordering baked in, hierarchy diagrams).

Net: heyoka is the closest relative *at the integrator/event-detection level*, and is very
likely faster and more mature there. What it doesn't have is the hierarchy-template layer,
which remains the actual differentiator of this package.

---

## 3. Comparison to REBOUND, `kozai` and SecularMultiple

### REBOUND

[REBOUND](https://github.com/hannorein/rebound) (Rein, H., & Liu, S.-F. (2012), "REBOUND: an
open-source multi-purpose N-body code for collisional dynamics," *Astronomy & Astrophysics*,
537, A128) is a mature, widely-used, **general-purpose** C-based N-body integrator: it handles
arbitrary particle counts and configurations (star clusters, planetesimal disks, arbitrary
hierarchies or none at all), with many integrators (WHFast, IAS15, ...) and an extensive
physics-extension ecosystem (REBOUNDx). It is faster and far more battle-tested than pyTIDES
for essentially everything it does, and it also installs on Windows via `pip install rebound`
(the pure-Python interface; using the C interface directly needs the MSVC compiler).

pyTIDES does not compete with that breadth -- it solves a much narrower problem (a hierarchical
star/planet/moon system, specifically) and leans entirely into that narrowness: a general
builder for hierarchical initial conditions, a semantic template catalog on top of it, and
plotting helpers that measure osculating elements against multi-body reference frames (e.g.
a circumbinary planet's binary barycenter).
Within that narrower scope, a few tradeoffs can still matter:

- **Arbitrary precision.** REBOUND's integrators are fixed double precision. pyTIDES can
  integrate at 128-bit (or higher) precision via `gmpy2`, useful for chaos-sensitive or very
  long-term integrations where double-precision roundoff matters.
- **No compiled extension to build for the Python-only path.** The core solver, the
  hierarchy builder, the 1PN correction and even the Numba-accelerated fast path are all
  pure Python/JIT -- no C compiler needed at all to install or to read/modify the physics.
- **Hierarchical initial conditions built in.** `HierarchicalSystem` builds the barycentric
  state of any hierarchy from each body's parent and Keplerian elements, and
  `HierarchicalSystemTemplates` ships 22 named star/planet/moon configurations (S-type,
  P-type, nested triples) on top of it. REBOUND also accepts orbital elements, for one particle at
  a time and relative to any `primary` (by default, the centre of mass of the particles already
  added); what it does not have is a description of the whole hierarchy as a tree, or named
  configurations.
- **A Taylor-series (automatic-differentiation-like) integration method**, rather than a
  symplectic or embedded Runge-Kutta scheme -- a genuinely different numerical approach that
  reaches high accuracy by increasing the series order rather than switching integrators.

On the other hand, REBOUND remains the better choice for large particle counts, long-term
integration campaigns, and the breadth of physics already implemented and peer-reviewed in
REBOUNDx (pyTIDES now also offers the full 1PN Einstein-Infeld-Hoffmann equations,
`physics="eih"`, the same treatment as REBOUNDx's `gr_full`, and oblate bodies (zonal
harmonics of any degree) with a fixed spin axis, like REBOUNDx's `gravitational_harmonics`, but REBOUNDx covers many more physical
effects, including evolving spins and tides). Collision *detection* exists in both (see README Features Guide §6),
but REBOUND additionally *resolves* collisions mid-simulation (merge, bounce) at scale via
tree-based algorithms; pyTIDES instead stops exactly at the contact event, which fits its fixed
hierarchy-template topology better than merging bodies into a different tree shape would.

### `kozai`

**`kozai`** (joe-antognini/kozai; Antognini, J. M. O. (2015), "Timescales of Kozai-Lidov
oscillations at quadrupole and octupole order in the test particle limit," *MNRAS*, 452(4),
3610-3619) is the closest *domain* match — hierarchical triples with terms up to
hexadecapole order and, optionally, 1PN precession and 2.5PN gravitational-radiation terms
(Blaes et al. 2002) — integrating the **secularly-averaged** (orbit-averaged) equations.
pyTIDES now has its own averaged models (`exotides.analysis.secular`: quadrupole and octupole
terms averaged over every orbit of any hierarchy, with optional 1PN precession and J2, and a singly
averaged model of a triple that integrates the outer orbit), with the equations of motion derived automatically from the averaged
Hamiltonian rather than written out; `kozai` goes further in the expansion (hexadecapole)
and in the dissipative terms (2.5PN), and pyTIDES keeps the full N-body integration next to
the averaged models, for checking one against the other.

### SecularMultiple

[SecularMultiple](https://github.com/hamers/secularmultiple) (Hamers, A. S., & Portegies Zwart,
S. F. (2016), "Secular dynamics of hierarchical multiple systems composed of nested binaries, with an
arbitrary number of bodies and arbitrary hierarchical structure," *MNRAS*, 459(3), 2827-2874; Hamers,
A. S. (2020), part III, arXiv:2004.08327), written in C++ with a Python interface, is the closest
relative of `exotides.analysis.secular.SecularHierarchy`: both average hierarchies with any number of
bodies. It goes further in the physics (2.5PN terms, tidal bulges and tidal friction, flybys and
supernovae), and since 2020 the user can choose which orbits are averaged and which are integrated
directly, with orbit-averaging corrections. pyTIDES has only the conservative terms (quadrupole and
octupole, 1PN precession and J2), and averages either every orbit or, in a triple, only the inner one.
What it adds is that the averaged models share the templates, elements and solver of the full N-body
equations, so the same system can be integrated both ways, the latter with the full 1PN equations,
zonal harmonics, user forces and double-double or arbitrary precision.

---

## 4. What "not general-purpose" actually means in this codebase

The README calls pyTIDES "deliberately not a general-purpose N-body package." Taken
literally, that's stronger than what's actually true of the code, and worth being precise
about:

**The integrator itself has no such restriction.** `TidesSolver` (`src/exotides/core.py`) is a
generic variable-order/variable-step Taylor ODE solver with no notion of "N-body" or
"hierarchy" at all — the proof is that `tests/core/test_lorenz.py` hands it the Lorenz system
(not gravitational, not N-body) and it works unchanged. Its recurrences no longer have to be
written by hand either: `exotides.generic.make_mincseries` traces a right-hand side written as
an ordinary Python function and generates its Taylor series generator automatically, the role
that MathTIDES plays for the original TIDES (`tests/core/test_generic.py`).

*Hand-written or generated?* In pure Python, a generated generator runs about as fast as a
hand-written one (Newtonian N-body at order 20: within 10% for 2 to 5 bodies; pairwise 1PN:
equal for two bodies, up to ~1.5x slower for five). The decisive difference is compilation:
the hand-written Newtonian generator also has a Numba core, 40 to 90 times faster. The rule
followed in the package is therefore: hand-write only what has, or is worth, a compiled path
and is used constantly (Newtonian gravity, and the pairwise 1PN correction that predates the
generator); generate everything else (EIH, oblate bodies and their combinations), where writing
the recurrences by hand would be long and error-prone for no speed gain. Each hand-written
generator is checked against a generated one (`tests/core/test_generic.py`,
`tests/physics/test_zonal.py`). The generated operation lists now run compiled in double precision,
through a Numba interpreter of the list (`src/exotides/generic/_fast_tape.py`) compiled once for all
problems, which brings them within a factor of 2 to 4 of the hand-written Newtonian core. The
interpreter groups equal operations that do not depend on each other, so that the compiler processes
several at once, when the groups are large enough (`MIN_MEAN_GROUP`): up to 5 times faster with EIH.
Emitting straight-line code per system (as MathTIDES emits C) would close that last gap, at the
cost of a compilation per system that grows with its size; it is not done. Likewise,
`_nbody_mincseries_core`/`nbody_mincseries` (`src/exotides/nbody.py`) computes pairwise Newtonian
gravity for a fully generic `N = len(v) // 6` with no upper bound — the double loop over
`j, k in range(N)` doesn't know or care whether the system is hierarchical.

**What *is* scoped to hierarchies, specifically:**

- `HierarchicalSystemTemplates`'s catalog validation (`MAX_STARS = 3`, `MAX_PLANETS = 2`,
  `MAX_MOONS = 1` in `src/exotides/hierarchy.py`) is a self-imposed limit on what the
  *named template catalog* documents and draws — not a limit on the solver. Nothing stops
  a caller from driving `TidesSolver` + `nbody_mincseries` directly with a hand-built state
  vector of, say, 50 bodies; it would integrate the pairwise-Newtonian dynamics correctly.
  `tests/core/test_fast_nbody.py`'s `build_ring_system` does exactly this — it builds systems up
  to 16 bodies via `HierarchicalSystem` directly (not a catalog template) purely to measure
  how the Numba speedup scales with `N`, which only works because nothing below the catalog
  layer objects to going past 5 bodies.
- `HierarchicalSystem._build_subsystems()`/`_place()` (`src/exotides/orbital.py`) — the
  convenience layer that turns a tree of Keplerian elements into barycentric initial
  conditions — assumes a well-defined "what's interior to this body" partial order. A star
  cluster or planetesimal disk has no such natural order, so this layer specifically
  (not the integrator) doesn't generalize to those cases without being bypassed entirely.
- **Collisions are always terminal by design** (README, Features Guide §6): appropriate
  when the topology is a fixed hierarchy tree that a merge would invalidate, but exactly
  wrong for star-cluster-scale dynamics, where mergers are routine, not exceptional.
- **No algorithmic scaling for large N**: the pairwise loops are O(N²) per Taylor order per
  step, in Python/Numba, with no tree-code approximation (Barnes-Hut), no softening, and no
  general close-encounter regularization (`exotides.integrators.close_approach` regularises one
  very eccentric binary of the hierarchy at a time, with KS or a Sundman time transformation, but
  there is no chain regularisation of arbitrary encounters). This is a real practical ceiling on N even
  though it's not a hard-coded one.

So the accurate statement is: **the Taylor-series N-body engine is generic; the template
catalog, the binary-tree (Jacobi-type) construction of initial conditions, the
always-terminal collision model, and the absence of large-N performance techniques are
what's specifically built for —and scoped to— hierarchies.**

---

## 5. Future work

**Done since the first releases**, as alternative right-hand sides or drivers around the same
propagator: secularly averaged equations (`exotides.analysis.secular`, for any hierarchy),
user forces (`exotides.forces.Force`, e.g. drag or a tidal acceleration written as a Python
function), variational equations and chaos indicators (`exotides.analysis.variational`), hierarchical
Jacobi coordinates (`exotides.jacobi`, with every physics and user force), an integrator for
binaries that become very eccentric (`exotides.integrators.close_approach`: Jacobi coordinates,
switching to KS regularisation of the pair or to a Sundman time transformation while it is),
double-double arithmetic (`TidesSolver(precision="dd")`) and process-parallel
ensembles (`exotides.analysis.ensemble`).

**Still open**, roughly in increasing order of effort:

- *Evolving spins and tides.* The oblateness model is the conservative part of the problem with
  the spin axes held fixed; equilibrium-tide or constant-time-lag models (Eggleton, Kiseleva &
  Hut 1998) need three spin components per body in the state, driven by the torque of the
  bulge. The tidal acceleration itself can already be supplied as a `Force`; the spin equations
  need a right-hand side with the extra variables, which `make_mincseries` can generate. The
  same applies to the Kozai-Lidov test problem (`tests/hierarchy/test_kozai_nbody.py`), which gravity
  alone drives to a terminal collision.
- *Regularisation of more than one pair* (chain or algorithmic regularisation) and KS with
  velocity-dependent forces (1PN, user forces); `exotides.integrators.close_approach` regularises
  one Newtonian pair with KS, and with other physics only transforms the time (Sundman), which
  spreads the steps along the orbit but keeps the round-off growth of Cartesian coordinates.
- *Encke-type integration* of the perturbation from an analytic Kepler orbit. It would need the
  reference orbit to be re-anchored analytically at every step, which the step loop of
  `TidesSolver` has no hook for.
- *Per-system code generation* (straight-line Numba or C code from the operation list), and an
  optional heyoka backend for the same right-hand sides.

**Tried and left out.** *Multirate integration on the Jacobi tree* (a multiple-time-step
splitting in the manner of r-RESPA: the outer Jacobi vectors drift on their Kepler orbits with a
macro step, and the inner subsystem is integrated with Taylor steps between them, with the outer
positions frozen and the tidal impulses applied to the outer velocities). A prototype on a
hierarchical triple with a 77:1 period ratio over two outer periods: the inner integration alone
takes as many Taylor steps as integrating the whole system (3900 against 3000-3500), because the
inner orbit must still be resolved and, in a triple, every pair depends on the inner vector, so
no pair evaluation is saved; and the coupling sampled with a macro step longer than the inner
period aliases (the resonances known from multiple-time-step methods), giving errors of 1e-3 to
4e-2 at any order, against 6e-5 in 0.13 s for the Taylor integrator. With individual (block) steps per Jacobi vector instead, the step of
an outer vector is still limited by the fast harmonics that the inner orbit imprints on its
acceleration, which at high Taylor order shorten it almost as much as for the inner vector. Both
pay only with many slow-only pairs, that is, with many more bodies than this package targets.

*A symmetric Hermite-Obreshkov integrator* on the same Taylor coefficients (order 2m, with the
time-symmetric step h = (sigma(y_n) + sigma(y_n+1))/2 found together with y_n+1 by Newton
iteration). It is reversible to round-off, and on a reversible problem its energy error stays
bounded instead of drifting (Kepler e = 0.5 over 2000 periods at tolerance 1e-12: 3.7e-11
throughout, against a linear drift to 3.9e-10 for `TidesSolver` at the same tolerance). But it is
implicit and about 10 times slower per unit time, and the explicit integrator at a tighter
tolerance is both better and faster: over the same run, 2.7e-13 in 2.6 s at 1e-14 and 2.2e-14 in
3.2 s at 1e-16, against 3.7e-11 in 34 s. The drift it removes is the round-off and truncation of
a method that can simply be run closer to machine precision.

**Left out by design: symplectic integrators.** The package integrates with Taylor series
(`TidesSolver`, and the integrators built on its coefficients); changes of variables (Jacobi,
Sundman, KS) are integrated by the same method. Symplectic splittings (Wisdom-Holman in
hierarchical Jacobi coordinates and hybrids that hand close encounters to an accurate
integrator, as in TRACE) are well served by REBOUND and are not part of it.
