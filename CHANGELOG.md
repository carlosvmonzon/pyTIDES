# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `exotides.generic.make_mincseries`: Taylor series generator for an arbitrary ODE system
  written as an ordinary Python function, the role MathTIDES plays for the original TIDES.
  The function is traced once (`exotides.generic.tracing`) and the recorded elementary operations
  (`+ - * / **`, `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`) are replayed at every order with
  the recurrences of `exotides.core`, in double or arbitrary precision. The N-body problem
  is a particular case; `nbody_mincseries` remains its hand-written generator, for its Numba
  path (in pure Python, the generated and hand-written generators run at about the same speed).
- Test `test_generic.py`: elementary operations and nonlinear, non-autonomous ODEs against
  closed-form solutions (forced oscillator, logistic, Riccati near its pole); conserved
  quantities (pendulum, Lotka-Volterra, a free rigid body tumbling near its unstable axis,
  the Jacobi constant of the restricted three-body problem); Lorenz and Kepler against the
  hand-written generators of the C TIDES examples; the N-body problem written as a plain
  Python function against `nbody_mincseries`; 200-bit precision.
- `physics="eih"`: the full 1PN Einstein-Infeld-Hoffmann N-body equations
  (`eih_mincseries` in `exotides.relativity`, next to the pairwise correction; harmonic
  gauge, as in Newhall, Standish & Williams 1983), with the
  same `speed_of_light` argument and parameter layout as `physics="pn"`. Unlike the
  pairwise dominant-mass correction, it is valid for comparable masses and includes the
  three-body cross terms. Its series generator is built with `make_mincseries`. Test
  `test_eih.py`: total-mass precession recovered for equal and 2.5:1 mass pairs, agreement
  with `physics="pn"` in the test-particle limit, the relativistic precession of an
  S-type planet in a wide binary through the template API, and Mercury's perihelion
  advance (43 arcsec per century) with the real speed of light.
- Oblate bodies: `oblateness={body_idx: {"J2", "J3", ..., "radius", "axis" or "i"/"lan"}}` in
  `HierarchicalSystemTemplates.solve_nbody`/`solve_hierarchy`/`make_nbody_solver`, with
  `exotides.zonal` (`make_zonal_mincseries`, `append_zonal_params`, `zonal_potential_energy`,
  `j2_secular_rates`, `spin_axis`). Any number of bodies may be oblate, each with its own
  spin axis fixed in the integration frame, acting on every other body with the reaction on
  itself. It combines with `physics="newtonian"`, `"pn"` and `"eih"`: the zonal terms are added
  to the corresponding accelerations (for `"pn"`, through the new traced form of the pairwise
  correction, `exotides.relativity.pn_pairwise_accelerations`; for `"eih"`, through
  `eih_accelerations`). Test `test_zonal.py`: accelerations against the gradient of the J2
  potential, conservation of energy and of the angular momentum along the axis, first-order
  nodal and apsidal rates, rotation covariance, a sun-synchronous Earth orbit, a moon of an
  oblate planet through the template API, double vs 128-bit coefficients, and, with
  relativity, agreement with `nbody_pn_mincseries`/`eih_mincseries` for J2 = 0, additivity
  of the J2 and relativistic precessions, and the solar-J2 contribution to Mercury's
  perihelion advance (0.028 arcsec per century).
- Zonal harmonics of any degree for the oblate bodies (`"J3"`, `"J4"`, ... next to `"J2"`), with every
  physics, coordinates, precision and integrator of the N-body equations; the averaged models raise
  `ValueError` for anything but J2. `oblate` arguments take body indices (J2 only), an `oblateness`
  specification or `(index, degrees)` pairs (`exotides.zonal.zonal_structure`). Tests: potential
  gradient up to J8, conservation, mean rates of each harmonic from J2 to J5 against Lagrange's
  planetary equations, and the precession of a close moon of Jupiter with J2, J4 and J6.
- Very eccentric binaries (`exotides.integrators.close_approach.CloseApproachIntegrator`, also
  importable from `exotides`): Taylor integration in hierarchical Jacobi coordinates that
  regularises a bottom binary of the tree while its osculating eccentricity is above `e_enter`
  (0.9; it goes back below `e_leave`, 0.85), with the switches located exactly by events and
  the outputs on the requested grid. The regularised mode is KS with Newtonian gravity and a
  Sundman time transformation dt = r^(3/2) ds in the same Jacobi coordinates with 1PN, oblate
  bodies or user forces. At e = 0.99999 the energy is kept to 4e-15 (4e-10 in Jacobi
  coordinates); in a ZLK cycle to 1 - e = 2.6e-3, to 1.4e-13 (1.1e-12); with an oblate body and
  e = 0.95, to 2.2e-13 in three times fewer steps (Sundman mode). `integrate_physical_time`
  accepts `stop_events`. Test `close_approach/test_integrator.py`; the Kepler and triple states of the KS
  tests moved to `tests/helpers/systems.py`.
- Hierarchical Jacobi coordinates (`exotides.jacobi`: `JacobiTransform`,
  `make_jacobi_mincseries`): `coordinates="jacobi"` in `solve_nbody`/`solve_hierarchy`
  integrates the barycentre and the relative vector of every orbit of the hierarchy, with one
  error-control group per vector, and returns barycentric states (double or arbitrary
  precision). Any `physics`, `oblateness` and `forces` can be combined with it:
  `exotides.forces.make_nbody_mincseries(..., orbits=...)` traces `jacobi_nbody_rhs`, where the
  pair separations come from the Jacobi vectors, the Newtonian part is applied pair by pair
  (with exact zeros where both bodies lie on the same side of an orbit) and the 1PN, J2 and
  user-force terms are computed for the bodies and mapped to the Jacobi vectors (new options
  `separations`, `velocity_differences` of `pn_pairwise_accelerations`/`eih_accelerations`, and
  `newtonian=False` of `eih_accelerations` for its 1PN terms alone; the new
  `exotides.forces.nbody_accelerations` is shared by both coordinates). In a triple with an
  800:1 period ratio, at tolerance 1e-15, the energy error drops 20 times (40 with the inner
  companion oblate) and the inner orbit returns 13-70 times closer to its start after a
  forward-backward integration (Newtonian, J2, "pn", "eih"), with the same steps and about
  the same cost as in barycentric coordinates. Orbits that do not form a tree, and masses in `p` other
  than those of the transform, raise an error. Test `test_jacobi.py`.
- `TidesSolver` options: `error_groups` (a tolerance and a step proposal per group of
  variables; `exotides.core.vector_error_groups` builds one group per 3-vector),
  `compensated_summation` (Kahan summation of the state update, on by default) and
  `order_rule` (`"jorba-zou"`, the new default, or `"tides"`).
- Compiled generic generators: the operation list recorded by `make_mincseries` is executed by
  a Numba interpreter (`exotides.generic._fast_tape`) in double precision, bitwise identical to the
  Python replay and 60-75 times faster (EIH); every traced generator (EIH, `physics="pn"`,
  J2, user forces, any ODE) uses it when Numba is installed. When there are enough equal
  operations that do not depend on each other, a second version of the interpreter processes them
  in groups, several at once: a whole EIH integration takes 1.8 times less with 3 bodies, 3 with 5
  and 4 with 8, with the same results bit by bit (`test_generic.py`).
- User forces (`exotides.forces`: `Force`, `linear_drag`, `make_nbody_mincseries`):
  `forces=[...]` in `solve_nbody`/`solve_hierarchy`/`make_nbody_solver` adds accelerations
  written as Python functions, with their own parameters in `p_init`, to any `physics` and
  `oblateness`. Test `test_forces.py`.
- Lense-Thirring (frame-dragging) force of a rotating body, `exotides.forces.lense_thirring(body,
  spin, speed_of_light)`: leading spin-orbit terms with the reaction on the rotating body, valid
  for comparable masses, with a fixed spin. Test `test_lense_thirring.py`: nodal and apsidal rates
  for mass ratios up to 1, the node of LAGEOS (31 mas per year), conservation of the
  momentum including the spin-orbit term, and the same trajectory in Jacobi coordinates and in
  double-double, with EIH and J2.
- Output at given times: `times=` in `TidesSolver.solve`, `solve_nbody`, `solve_hierarchy` and
  `solve_dd`, instead of `tend` and `dt`. Test `test_output_times.py`.
- Events at the minima and maxima of a function: `Event(kind="minimum")`, `"maximum"` or
  `"extremum"`, and `closest_approach_event`. The entries of `last_events` also hold the `kind` of the
  event and the `value` of its function. Test `test_event_extrema.py`.
- Variational equations and chaos indicators (`exotides.analysis.variational`: `VariationalSystem`,
  `VariationalResult`): tangent dynamics by forward-mode differentiation while tracing, MEGNO,
  FLI, largest Lyapunov exponent and the Lyapunov spectrum (QR renormalisation), for any ODE, the
  N-body equations (`nbody`) or a template (`from_template`), in double, double-double or arbitrary
  precision (`precision=`), forwards or backwards in time. Test
  `test_variational.py`: finite-difference Jacobian of the EIH+J2+force N-body equations,
  an exactly solvable linear system, MEGNO limits (oscillator, Kepler, Henon-Heiles regular and
  chaotic), the Lorenz spectrum and its sum, a stable star-planet-moon system.
- Sundman time transformations (`exotides.integrators.close_approach.TimeTransformedSystem`, with
  `g = r_ij**alpha` or `g = 1/U`), with output at physical times
  (`exotides.integrators.close_approach.sundman.integrate_physical_time`, shared with the KS
  regularisation). Test `close_approach/test_sundman.py`.
- `TidesSolver(precision="dd")`: double-double arithmetic (~32 digits), with the Taylor coefficients
  compiled by Numba (`exotides.integrators.doubledouble`) and the steps, output and events of the
  other precisions. It takes the steps of a 128-bit `gmpy2` integration and agrees with it to ~1e-29,
  about 30 times faster. For the N-body generators and any traced right-hand side (`make_mincseries`,
  `make_nbody_mincseries`) made of `+ - * /` and integer or half-integer powers. `solve_dd` does it
  in one call. `precision="double"` and `"mpfr"` are `is_mpfr=False` and `True`. Test
  `test_doubledouble.py`.
- `compute_energy`, `vector_norm` and `JacobiTransform` compute with `mpfr` states at the precision of
  the states, not at that of the current `gmpy2` context (53 bits by default, which hid the accuracy
  of a `"dd"` run); `compute_energy` then reads float masses and G as decimals, as the integration does.
- Event times in `mpfr` are located to the working precision (to 1e-13 before), and
  `collision_event` computes the distance in it.
- `precision="double"`, `"dd"` or `"mpfr"` in `solve_nbody`/`solve_hierarchy`. `"dd"` works with
  any physics, oblateness, forces and coordinates, and has tolerance 1e-30 by default. `"dd"` and `"mpfr"` read the inputs as decimals and compute the initial conditions at high
  precision, spin axes of oblate bodies included. `is_mpfr` keeps its meaning.
- Averaged hierarchies (`exotides.analysis.secular`). `SecularHierarchy`: equations averaged over
  every orbit of any hierarchy of N bodies, given as a tree, a template (`from_template`) or an
  N-body state (`from_state`), with the quadrupole and octupole terms of every pair of nested
  orbits, the octupole-order term of three nested orbits, optional 1PN precession and oblate bodies
  (averaged J2 with fixed spin axes). `SecularTriple`: the case of three bodies.
  `SinglyAveragedTriple`: a triple averaged over the inner orbit only, which keeps the evection.
  Equations of motion from the averaged Hamiltonian by automatic differentiation. They warn when the
  solution leaves their validity (`validity`, `VALIDITY_LIMITS`: hierarchy, averages over an outer
  and over the own orbit, pericentre inside an oblate body), with limits calibrated against direct
  integrations. Tests `test_secular.py` and `test_secular_hierarchy.py`: averaged terms against
  quadrature for three to five bodies, conservation laws, test-particle ZLK maximum eccentricity,
  1PN and J2 precession rates, and ZLK cycles, J2 quenching, a moon's evection, a 3+1 chain and a
  2+2 quadruple against direct integration.
- Parallel ensembles (`exotides.analysis.ensemble`: `run_ensemble`, `solve_hierarchy_ensemble`,
  and `megno_ensemble` for stability maps) on worker processes, with a `progress` callback and
  `on_error="return"` to keep going when a case fails. `mpfr` needs `processes=1` (workers do not
  inherit the precision of `gmpy2`); `"dd"` works in parallel. Test `test_ensemble.py`.
- Figures of these results in `exotides.plotting`: `plot_chaos_indicators`, `plot_stability_map`,
  `plot_secular_evolution`, `plot_energy_error` and `plot_close_approach`. Test `test_plotting.py`.
- `animate_orbit(escape_radius=...)` draws a fixed escape sphere (a circle in 2D) around the reference
  point, without removing bodies; `marks=` shows where a body is at given states and `hold_frames=` pauses on
  the last frame. The animation of the Pythagorean problem uses them, up to t = 63, to show the escape of m = 3.
- Kustaanheimo-Stiefel regularisation of one pair (`exotides.integrators.close_approach.KSRegularizedSystem`), with
  the other bodies in the same fictitious time and output at physical times; it integrates
  through collisions. Test `close_approach/test_ks.py`: head-on collision orbit, e = 0.9999, agreement with the
  plain integration of a triple.
- Tests `test_roundoff.py` (Brouwer's law with and without compensated summation, energy drift
  of a barycentre offset from the origin and its removal in Jacobi coordinates, time
  reversibility) and `test_zonal.py`/`test_eih.py` updates.
- `docs/mathematics.pdf` (source `mathematics.tex`): the equations that the package integrates, the numerical method and the
  approximations of each model.

### Changed
- The Numba core of the Newtonian N-body series (`_fast_nbody._fast_newtonian_core`) runs over the
  pairs in its innermost loops, so that the compiler processes several at once: 1.9 times faster
  with 3 bodies, 3 with 6 and 5 with 10, the coefficients being the same bit by bit
  (`test_fast_nbody.py` now checks it against the pure-Python core; the speedup measurement is only made when
  it is run as a script).
- The Numba core of the Newtonian series in Jacobi coordinates does the same from 5 bodies on:
  1.2 times faster with 5, 2 with 8 and 3 with 12, the coefficients being the same bit by bit
  (checked in `test_jacobi.py`). With fewer bodies the pair-by-pair core is faster and is still used.
- With 2 or 3 bodies the barycentric series use a pair-by-pair Numba core too, 1.5 and 1.2 times
  faster than the vectorized one.
- `use_numba="scalar"` or `"vectorized"` picks by hand the version of the compiled core, in double
  precision, wherever `use_numba` is accepted (hand-written and traced generators, the template API,
  the averaged models, `VariationalSystem` and `CloseApproachIntegrator`); by default the faster one
  for the problem is chosen. Other strings raise `ValueError`.
- **The template API returns the bodies in the order of the template** (`masses`, `elements`): the
  states, `p_init` and `nodes` of `initial_conditions`, `solve_nbody`, `solve_hierarchy` and
  `build(...).generate()`. Until 2.0.1 they followed a traversal of the tree, which is another order
  in `star_two_planets_inner_moon`, `binary_two_s_planets`, `binary_two_s_planets_one_moon` and
  `triple_star_two_s_planets`: code that uses positions in the state of these four must be adapted.
  A `HierarchicalSystem` built by hand keeps the old order by default (`order="added"` for the new).
- Package layout: the modules the rest of the package builds on stay at the top level (the
  solver, the physics, the system builders and their coordinates, among them the new `forces` and
  `jacobi`), with the series generator of arbitrary ODEs in `exotides.generic` (`mincseries`,
  `tracing`, `_fast_tape`), and the extensions that the rest does not depend on are grouped in two
  subpackages: `exotides.integrators` (alternatives
  to `TidesSolver`: `close_approach`, with `sundman`, `ks` and `integrator`, and `doubledouble`)
  and `exotides.analysis` (`variational`, `secular`, `ensemble`). The modules of earlier releases
  keep their paths, and every public name is still importable from `exotides`. The tests are
  grouped in subfolders by subject (`tests/core`, `physics`, `hierarchy`, `integrators`,
  `analysis`); pytest finds `tests/helpers` through `pythonpath`, and each test file still runs
  directly as a script from any directory.
- `order_rule="jorba-zou"` is the default order rule (order ceil(-ln(tol)/2 + 1): 15 at 1e-12,
  20 at 1e-16), and `maxord` defaults to 40. At equal error it takes 2-3 times fewer steps
  (1.6-2.6 times less time with Numba) than the C TIDES rule, still available as
  `order_rule="tides"`; at the same tolerance it can return a larger error (up to about 5 times on an
  e = 0.5 Kepler orbit, and the same at 1e-16).
- The state update uses compensated (Kahan) summation by default
  (`compensated_summation=False` restores the plain sum).
- The Newtonian cores (pure Python and Numba) evaluate each pair once and apply it with
  opposite signs to both bodies; results agree with the previous ones to round-off.
- `physics="pn"` now uses the traced generator (compiled with Numba) instead of the
  hand-written pure-Python one; `use_numba=True` is accepted with `oblateness`.
- `exotides.zonal.make_zonal_mincseries` delegates to `exotides.forces.make_nbody_mincseries`.
- `eih_rhs` delegates to the new `eih_accelerations` (identical results).
- `TidesSolver` with `error_groups`: the norms of all the groups come from one array reduction
  per step instead of one per group and order (identical steps). A group whose high-order
  coefficients vanish, such as a body at rest, no longer slows every step down; with the
  per-vector groups of Jacobi coordinates the step control costs about what it costs with a
  single group.
- `TidesSolver` with events evaluates the Taylor polynomial at the end of each step once instead
  of twice (it was evaluated for the events and again to advance the state; identical results).
- The hand-written Kepler and Lorenz series generators of the tests moved from
  `tests/helpers/precision.py` to their own module, `tests/helpers/reference_problems.py`
  (still importable as `from helpers import ...`).
- README introduction and Features Guide §4, `docs/design-notes.md` (heyoka comparison,
  future work) and the `HierarchicalSystemTemplates` docstrings describe the full 1PN
  equations, oblate bodies and generic right-hand sides.

### Fixed
- `TidesSolver.solve` raises `FloatingPointError`, with the time, when the state stops being finite
  (two bodies colliding) instead of returning NaN.
- Events: two crossings within one step (a grazing collision) are now found. The event functions
  were only evaluated at the two ends of each step, which the longer steps of
  `order_rule="jorba-zou"` made more likely to matter; now they are evaluated at 9 points of the
  step, with a search for the extremum where the function comes close to zero without changing
  sign. On an e = 0.6 orbit, contacts are found down to a relative depth of 1e-7 with either
  order rule. An event may be recorded more than once per step. Watching events costs more per
  step (three collision events in a three-body system: 100 us per step instead of 42).
- Events: a crossing exactly at the end of a step was missed. The search now starts from the last
  nonzero value of the previous step.
- `TidesSolver` no longer stops with "all Taylor coefficients are zero" at an equilibrium. When
  every coefficient of order >= 1 vanishes, the state is kept constant (the exact solution of an
  autonomous system) up to the next output point, where the series is evaluated again, so
  coefficients that vanish only momentarily in a non-autonomous system are still followed; a
  `RuntimeWarning` reports it once per integration. As a consequence, single-body templates are
  now integrated like any other: `solve_nbody` no longer raises for them, and `solve_hierarchy`
  no longer special-cases them.

### Removed
- The work-in-progress J2 term of v2.0.0 (`nbody_j2_mincseries`, which raised
  `NotImplementedError`, and the `include_j2` path of the hand-written N-body generator),
  and its module `exotides.j2`, replaced by `exotides.zonal` above. It only supported
  one (heavy, light) pair with the spin axis along z, and misread its parameters when combined with
  the 1PN speed of light. The hand-written generator now reserves 13 auxiliary series per pair instead of 22.

## [2.0.1] - 2026-11-06

No change in behaviour: documentation, code comments, package metadata and CI only.

### Changed
- Package description in `pyproject.toml`: "for small-N gravitational systems, with
  ready-made hierarchical templates up to five bodies", matching the package's scope.
- Documentation brought up to date with v2.0.0: README (default `"original"` step-size
  controller and the current comparison with `"pytides"`, precision handling, the
  hierarchy convention and what the S/P labels do, 1PN accuracy for comparable masses),
  `docs/design-notes.md`, module docstrings and test docstrings; references to scripts and
  paths that are not part of this repository were removed.
- All code comments are now in English. Several comments in `core.py`'s series-algebra
  routines had drifted one function down and were moved back to the routines they
  describe.

### Removed
- Unused `REPO_DIR` test helper, which pointed outside the repository.

### Fixed
- CI: the ruff version specifier is quoted, so `pip install "ruff>=0.16"` no longer
  redirects its output to a file named `=0.16`.

## [2.0.0] - 2026-11-04

### Added
- `TidesSolver(stepsize_controller=...)`, choosing between `"original"` (Abad et al. 2012,
  Algorithm 924) and `"pytides"`, also exposed through
  `HierarchicalSystemTemplates.solve_nbody`/`solve_hierarchy`/`make_nbody_solver` (first
  tagged as v1.0.0).
- `exotides.j2`: a continuous J2 (oblateness) term, as work in progress.
  `nbody_j2_mincseries` raises `NotImplementedError` until it has been validated.
- Tests `test_hierarchical_construction.py` and `test_conservation_integrals.py` (see the
  construction fix below) and `test_orbital_elements.py`.

### Changed
- **Breaking:** the default `stepsize_controller` is now `"original"` instead of
  `"pytides"`. `"pytides"` is equivalent to `"original"` at a looser, order-dependent
  effective tolerance `TOL^(q/(q+1))`; it is kept as an alternative, but it stopped being
  the default after producing a spurious instability in long integrations of hierarchical
  systems with a short inner period.
- Relicensed from MIT to GPL-3.0-or-later, matching the original TIDES (first tagged as
  v1.1.0).
- N-body and hierarchy setup information is printed with plain `print` instead of
  `logging`.

### Fixed
- `HierarchicalSystem` placed each body at its *own* position on its orbit,
  with `mu = G * (M_interior + m_body)`, even when other bodies were bound to
  it. That only works when those bodies (a moon, an S-type planet) have
  negligible mass. For a 2+2 quadruple with equal masses -- `A`-`B` and
  `C`-`D` at `a = 1`, `(A,B)`-`(C,D)` at `a = 100`, all circular -- `D` added
  around `C` gave the `C`-`D` barycenter half the inner orbital velocity and
  the outer orbit came out hyperbolic (`a = -5.75`, `e = 18.5`). The
  `_resolve()`/`_interior_reference()`/`_local_interior()` scheme and its
  final barycentering pass are replaced by an explicit binary tree of nested
  subsystems (`_build_subsystems()`): orbits are merged in ascending `a`, each
  joining the body's subsystem to its parent's, and `_place()` puts each
  subsystem's barycenter on its orbit with `mu = G * (M_inner + M_outer)`.
  This is exact for any hierarchy and barycentric by construction.
  **Convention change:** a body's `elements` now describe the orbit of its
  subsystem's barycenter (the body plus any descendants on tighter orbits),
  not of the body itself. The `add_body` API and the 22 catalog templates
  are unchanged. 13 templates give identical initial conditions (to
  round-off). The 9 with a nested massive companion (moons, planets around a
  secondary star) shift by `~1e-4` (positions) to `~2e-3` (velocities),
  relative, for planet/moon masses `1e-3`/`1e-5`. See
  `tests/test_hierarchical_construction.py`.
- `orbital.cartesian_to_keplerian()` silently returned `aop = 0.0` whenever the
  orbital plane coincided with the reference (x, y) plane (`i = 0` or `i =
  pi`), even when `e > 0` -- discarding the orbit's real in-plane periapsis
  orientation instead of folding it into `aop` under the standard `lan = 0`
  convention for this degenerate case. The forward direction
  (`keplerian_to_cartesian`) was never affected: with `i = lan = 0` it
  reduces to a single 2D rotation by `aop`, so building a system from a given
  `aop` always placed bodies correctly. Only the inverse (Cartesian-to-elements)
  conversion was broken, which meant `aop`/argument-of-periapsis time series
  extracted from a coplanar integration (e.g. to study apsidal precession)
  always came back identically zero, regardless of the actual dynamics. Fixed
  by computing `aop` directly from the eccentricity vector's in-plane angle
  when the ascending node is undefined, with a sign flip for the retrograde
  (`h_z < 0`) case; see `tests/test_orbital_elements.py`.
- `HierarchicalSystem._resolve()` computed each body's placement using
  `mu = G * (central_mass + child.sys_mass)`, where `child.sys_mass` was that
  body's own mass *plus every descendant added under it*, unconditionally.
  That's the right mass to use when a child's descendants are genuinely
  nested far tighter than the child's own orbit (a moon under a planet, a
  planet under a star) -- their mass is negligible relative to what they're
  chained under, so the approximation is harmless. It's wrong whenever a
  later-added descendant's own orbit is *not* much tighter than the level
  being resolved and its mass isn't negligible either: `child.pos`/`child.vel`
  are assigned as that body's own individual position/velocity, not a
  subtree barycenter, so the two-body `mu` used to place them must match --
  only `child.mass`, not its whole subtree.
  This was silent for every template except the five "nested triple star"
  ones (`triple_star_chain`, `triple_star_s_planet`, `triple_star_s_planet_c`,
  `triple_star_s_planet_moon`, `triple_star_two_s_planets`), which all chain
  Star C's parent to Star B: for a real hierarchical triple, Star C's own
  orbit is *wider* than the inner pair's, and its mass is typically
  comparable to (not negligible next to) the inner pair's combined mass --
  exactly the conditions that make the bug severe rather than negligible.
  Concretely, for `m1=1.1`, `m2=0.9`, `m3=1.0 M_sun` (all in solar masses),
  `a_in=10`, `e_in=0.3` au, `a_out=60`, `e_out=0.2` au: Star B's *actual*
  osculating orbit around Star A came out as `a=140 au, e=0.95` instead of
  the requested `(10, 0.3)` -- not a marginal error, a completely different,
  far wider and more eccentric ellipse. Every quantity derived from that
  initial condition (apparent "disintegration" of the inner binary over a
  few thousand years, at any `a_out`, independent of the outer star's mass
  scaling behavior) was consequently spurious. `Star C`'s own orbit (anchored
  via `_interior_reference`, unaffected by this bug) was already correct in
  every case checked.
  Root cause fixed in `HierarchicalSystem._resolve()` (`child.mass` instead
  of `child.sys_mass`); the now-unused `Node.sys_mass` field and its
  propagation logic in `add_body()` were removed, along with the two other
  call sites that mirrored the same (buggy) convention for consistency:
  `HierarchicalSystemTemplates._check_moon_hill_stability()`'s Hill-radius
  estimate and `default_elements()`'s automatic moon-semi-major-axis pick
  (both now use a sibling's own `mass`, not its subtree total, matching the
  fix). No template's `parents` topology needed to change -- verified with a
  from-scratch audit of all 22 catalog templates, comparing each body's
  actual osculating elements (computed independently via
  `cartesian_to_keplerian`, not by trusting the generator) against the
  elements it was asked for.
  The lopsided (`~1e-3`) inner-pair mass ratio used for the `triple_star_*`
  dynamical examples in `tests/test_hierarchy.py` predates this fix and is
  no longer required for correctness; kept as-is for now since it doesn't
  affect what those examples verify.

## [0.1.1] - 2026-07-27

### Fixed
- `HierarchicalSystemTemplates.solve_hierarchy`/`solve_nbody` (`physics="pn"`)
  built relativistic runs without ever checking the pairwise mass-ratio
  quality, so the `UserWarning` defined in `exotides.relativity.warn_pn_quality`
  never surfaced through the template API -- e.g. a comparable-mass binary
  star (`binary_star`) integrated silently despite the "dominant mass" 1PN
  approximation being a poor fit for it. Now wired in, and the warning
  additionally names the offending template and the actual body names used
  by that system (matching plotting legends) instead of a generic
  "this system"/"body N" fallback.

### Changed
- README: removed a stale reference to `experiments/` (deleted from the
  repo), documented the `physics="pn"` mass-ratio quality warning above,
  and corrected the pytest test count (19 -> 23).

## [0.1.0] - 2026-07-26

Initial feature set.

### Added
- Taylor-series (TIDES) N-body integrator (`TidesSolver`), variable-order/
  variable-step, with double precision and arbitrary precision (via
  `gmpy2`) support.
- Newtonian N-body right-hand-side generator (`nbody_mincseries`), with an
  optional Numba-accelerated fast path (`exotides._fast_nbody`).
- `HierarchicalSystem` builder and Jacobi-ordering/interior-reference
  convention for assembling barycentric initial conditions from a tree of
  Keplerian elements.
- `HierarchicalSystemTemplates` catalog of 22 named hierarchical
  configurations (single/binary/triple stars, S-type/P-type planets,
  moons).
- Simplified pairwise 1PN relativistic correction (`exotides.relativity`),
  verified against the analytic GR apsidal-precession formula.
- Zero-crossing/collision event detection (`exotides.events`), ported from
  the original C TIDES library's event subsystem.
- Trajectory/orbital-element/Newtonian-vs-PN comparison plotting helpers
  (`exotides.plotting`).
- pytest-based verification suite (19 tests) covering Kepler/Lorenz
  closure regressions, every hierarchy template, real multi-star exoplanet
  systems, Kozai-Lidov cycling, 1PN precession, Numba correctness/speedup,
  and event detection -- each test also remains runnable directly
  (`python tests/test_foo.py`) to generate plots/animations.
- MIT `LICENSE`, packaging metadata (`authors`, `classifiers`, `keywords`,
  `readme`), and minimum dependency version pins in `pyproject.toml`.
- GitHub Actions CI (lint job + test matrix across OS/Python versions) and
  a `ruff`-based `pre-commit` hook.
- Coverage measurement (`pytest-cov`) wired into the test suite and CI
  (currently 69% of `exotides`; `plotting.py` reads low by design since
  the automated suite skips figure generation -- see `pyproject.toml`'s
  `[tool.coverage.report]`).

### Fixed
- **`HierarchicalSystem._resolve()` violated the barycentric constraint
  (`sum(m_i r_i) = 0`, `sum(m_i v_i) = 0`) for any hierarchy 3+ levels deep
  (a body whose parent is itself non-root -- e.g. a moon around a planet,
  or a third star chained onto one component of an inner binary).** The
  previous incremental "shift the tree after every insertion" scheme only
  correctly re-centered the immediate subtree being adjusted; whenever a
  body's interior reference folded in an ancestor beyond its immediate
  parent (the documented nested-triple/circumbinary case), the required
  correction needed to reach further up the tree than the shift actually
  applied, silently leaving a residual net momentum/offset. Found via an
  independent, from-scratch reconstruction of four representative
  hierarchies (star-planet-moon, S-type and P-type binary planets, a
  nested stellar triple) while preparing `docs/paper.tex`'s validation
  section -- the residual was as large as ~5 (order-unity, not a rounding
  artifact) for the affected templates
  (`star_planet_moon`, `star_two_planets_inner_moon`,
  `star_two_planets_outer_moon`, `binary_s_planet_secondary`,
  `binary_s_planet_moon`, `binary_p_planet_moon`,
  `binary_two_s_planets_one_moon`, `triple_star_chain` and everything
  built on top of that chain). Replaced with a single barycentering pass
  after the whole tree is resolved (see `orbital.py`'s `_resolve`/
  `generate` docstrings for why this is unconditionally correct rather
  than a narrower patch): every one of the 22 catalog templates now
  satisfies both constraints to machine precision
  (`experiments/exp3_hierarchy_checks.py`).
- `HierarchicalSystem.add_body` now validates mass positivity, `elements`
  completeness, semi-major-axis positivity, and duplicate body names,
  instead of failing later with unclear errors (or, in the duplicate-name
  case, silently corrupting the hierarchy tree).
- A missing comma in `exotides/__init__.py`'s `__all__` was silently
  concatenating two entries (`vector_norm`, `nbody_mincseries`) into one
  invalid string, excluding both names from the declared public API.
- `tests/test_events.py`'s two-planet instability collision test used a
  configuration whose collision time is itself chaos-sensitive over dozens
  of orbits; retuned to a configuration that collides within the first few
  orbits (verified stable across tolerances and both construction paths),
  so the test isn't fragile to unrelated, legitimate floating-point-level
  changes elsewhere in the package.
