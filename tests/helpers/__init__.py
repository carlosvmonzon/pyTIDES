"""
tests/helpers/

Shared helpers for the tests/*.py scripts -- test-only support code, never
imported by the ``exotides`` package itself (see docs/design-notes.md), which
is why it lives under tests/ rather than as a top-level package of its own.
Import from here (``from helpers import ...``) rather than reaching into
individual submodules directly.

- precision            - std/mpfr parametrization helpers + PYTHON_DIR.
- reference_problems   - hand-written Kepler and Lorenz series generators
                         (the C TIDES examples), used as references.
- systems              - generic HierarchicalSystem builder, Kepler and
                         triple states from elements, samples of an orbit.
- orbital_analysis     - eccentricity vector and its angle, node and argument of pericentre,
                         and their precession rates.
- hierarchy_reference  - "smaller body" + Jacobi reference-frame selection
                         for src/exotides/hierarchy.py templates.
- catalog_runner       - solve-one-config-and-plot loop body.
- escape               - three bodies: escape radius (twice the virial radius)
                         and when the escape of a body is confirmed.
- event_helpers        - shared assertions for terminal-collision-event
                         tests (test_events.py).
"""

from .precision import (
    PYTHON_DIR,
    assert_close,
    parse_precision_mode,
    mpfr_available_or_skip,
    configure_precision,
    to_precision,
    vector_to_precision,
    solver_settings,
)

from .reference_problems import kepler_mincseries, lorenz_mincseries

from .systems import build_system, build_two_body_system, kepler_state, orbit_samples, triple_state

from .orbital_analysis import (
    eccentricity_vector_angles,
    inner_eccentricity,
    node_and_aop,
    node_and_aop_rates,
    precession_rate,
)

from .hierarchy_reference import (
    select_smaller_body,
    reference_template_indices,
)

from .catalog_runner import solve_and_plot_hierarchy

from .escape import escape_confirmed_since, escape_radius, relative_energy

from .event_helpers import assert_single_terminal_collision, print_collision

__all__ = [
    "PYTHON_DIR",
    "assert_close",
    "parse_precision_mode",
    "mpfr_available_or_skip",
    "configure_precision",
    "to_precision",
    "vector_to_precision",
    "solver_settings",
    "kepler_mincseries",
    "lorenz_mincseries",
    "build_system",
    "build_two_body_system",
    "kepler_state",
    "orbit_samples",
    "triple_state",
    "eccentricity_vector_angles",
    "inner_eccentricity",
    "node_and_aop",
    "node_and_aop_rates",
    "precession_rate",
    "select_smaller_body",
    "reference_template_indices",
    "solve_and_plot_hierarchy",
    "escape_confirmed_since",
    "escape_radius",
    "relative_energy",
    "assert_single_terminal_collision",
    "print_collision",
]
