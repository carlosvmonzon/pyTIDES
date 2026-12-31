"""
exotides/hierarchy.py

Reusable hierarchy templates for small astrophysical N-body systems.

The catalog is semantic: templates are named as systems a user may want to
simulate.  Planets in binary-star systems are marked as:

    S - circumstellar, orbiting one stellar component
    P - circumbinary, orbiting the binary barycenter

The S/P label is used only to validate a template and to choose its default
elements (``default_elements`` puts S-type planets inside the binary and
P-type planets outside it). The construction itself
(``HierarchicalSystem._build_subsystems``) does not read it: an S- and a
P-type planet share the same parent, and which bodies an orbit encloses is
decided by the semi-major axes alone. Elements passed explicitly to
``build``/``initial_conditions``/``solve_nbody`` must therefore be
consistent with the label.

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

from contextlib import nullcontext
from dataclasses import dataclass
import functools
import warnings

import numpy as np

from .core import TidesSolver, dd_context, resolve_precision, to_mpfr
from .forces import append_force_params, make_nbody_mincseries
from .jacobi import JacobiTransform, make_jacobi_mincseries
from .nbody import nbody_mincseries, nbody_pn_mincseries
from .orbital import HierarchicalSystem
from .relativity import append_pn_params, eih_mincseries, warn_pn_quality
from .zonal import append_zonal_params, zonal_param_count, zonal_structure

# Taylor-series generator for each ``physics`` choice. physics="pn" (pairwise
# dominant-mass 1PN) and physics="eih" (full 1PN, Einstein-Infeld-Hoffmann)
# also need the speed of light (``speed_of_light`` in solve_nbody/
# solve_hierarchy), in the same units as G, lengths and masses -- there is
# no universal default, so callers must pass one explicitly.
_PHYSICS_GENERATORS = {
    "newtonian": nbody_mincseries,
    "pn": nbody_pn_mincseries,
    "eih": eih_mincseries,
}
_RELATIVISTIC = ("pn", "eih")

# Integration coordinates offered by solve_nbody/solve_hierarchy.
COORDINATES = ("barycentric", "jacobi")


MAX_STARS = 3
MAX_PLANETS = 2
MAX_MOONS = 1

# A moon further out than this fraction of its parent planet's Hill radius is
# not reliably bound against the star's tidal perturbation (prograde orbits
# become unstable above ~0.4895 R_Hill; Domingos, Winter & Yokoyama 2006).
MOON_HILL_FRACTION = 0.4
# Fraction used by ``default_elements`` to leave comfortable margin under the
# hard limit above.
_DEFAULT_MOON_HILL_FRACTION = 0.2


@dataclass(frozen=True)
class HierarchyTemplate:
    """Semantic rooted hierarchy template."""

    key: str
    parents: tuple
    body_types: tuple
    orbit_classes: tuple
    title: str
    description: str
    default_names: tuple

    @property
    def n_bodies(self):
        """Total number of bodies in the template (root included)."""
        return len(self.parents)

    def count_type(self, body_type):
        """Number of bodies of ``body_type`` (``"star"``, ``"planet"``, or ``"moon"``)."""
        return self.body_types.count(body_type)

    def parent_name(self, body_idx, names):
        """
        ``names[parent_idx]`` for body ``body_idx`` (``None`` for the root),
        given a caller-supplied ``names`` sequence -- e.g. to look up a
        custom body name instead of ``default_names``.
        """
        parent_idx = self.parents[body_idx]
        return None if parent_idx is None else names[parent_idx]


def _tpl(key, parents, body_types, orbit_classes, title, description, names):
    return HierarchyTemplate(
        key,
        tuple(parents),
        tuple(body_types),
        tuple(orbit_classes),
        title,
        description,
        tuple(names),
    )


class HierarchicalSystemTemplates:
    """
    Catalog of user-facing hierarchy templates up to five bodies.

    Rules enforced by the catalog:

        - at most 3 stars
        - at most 2 planets, in any combination of S/P orbit classes and
          parents (two S-type planets sharing one star, two S-type planets
          on different stars, or two P-type circumbinary planets) --
          planet-planet interaction studies drive several catalog entries
        - at most 1 moon
        - stars orbit stars
        - S-type planets orbit one star
        - P-type planets orbit a binary-star subsystem
        - moons orbit planets
    """

    TEMPLATES = (
        _tpl(
            "single_star",
            [None],
            ["star"],
            [None],
            "Single star",
            "One isolated central star.",
            ["Star"],
        ),
        _tpl(
            "star_planet",
            [None, 0],
            ["star", "planet"],
            [None, "S"],
            "Star with one planet",
            "A planet orbiting a single star.",
            ["Star", "Planet"],
        ),
        _tpl(
            "star_planet_moon",
            [None, 0, 1],
            ["star", "planet", "moon"],
            [None, "S", None],
            "Star, planet and moon",
            "A planet orbits the star and one moon orbits the planet.",
            ["Star", "Planet", "Moon"],
        ),
        _tpl(
            "star_two_planets",
            [None, 0, 0],
            ["star", "planet", "planet"],
            [None, "S", "S"],
            "Star with two planets",
            "Two planets orbit a single star at different separations, for "
            "studying planet-planet gravitational interactions without a "
            "stellar companion.",
            ["Star", "Inner planet", "Outer planet"],
        ),
        _tpl(
            "star_two_planets_inner_moon",
            [None, 0, 0, 1],
            ["star", "planet", "planet", "moon"],
            [None, "S", "S", None],
            "Star with two planets, moon on the inner planet",
            "Two planets orbit a single star; a moon orbits the inner "
            "planet.",
            ["Star", "Inner planet", "Outer planet", "Moon"],
        ),
        _tpl(
            "star_two_planets_outer_moon",
            [None, 0, 0, 2],
            ["star", "planet", "planet", "moon"],
            [None, "S", "S", None],
            "Star with two planets, moon on the outer planet",
            "Two planets orbit a single star; a moon orbits the outer "
            "planet.",
            ["Star", "Inner planet", "Outer planet", "Moon"],
        ),
        _tpl(
            "binary_star",
            [None, 0],
            ["star", "star"],
            [None, None],
            "Binary star",
            "Two stars in a hierarchical binary.",
            ["Star A", "Star B"],
        ),
        _tpl(
            "binary_s_planet_primary",
            [None, 0, 0],
            ["star", "star", "planet"],
            [None, None, "S"],
            "Binary star with S-type planet around A",
            "A planet orbits one component of a binary star.",
            ["Star A", "Star B", "Planet A"],
        ),
        _tpl(
            "binary_s_planet_secondary",
            [None, 0, 1],
            ["star", "star", "planet"],
            [None, None, "S"],
            "Binary star with S-type planet around B",
            "A planet orbits the secondary component of a binary star.",
            ["Star A", "Star B", "Planet B"],
        ),
        _tpl(
            "binary_p_planet",
            [None, 0, 0],
            ["star", "star", "planet"],
            [None, None, "P"],
            "Binary star with P-type planet",
            "A circumbinary planet orbits the binary barycenter.",
            ["Star A", "Star B", "Circumbinary planet"],
        ),
        _tpl(
            "binary_s_planet_moon",
            [None, 0, 0, 2],
            ["star", "star", "planet", "moon"],
            [None, None, "S", None],
            "Binary star, S-type planet and moon",
            "An S-type planet in a binary star has one moon.",
            ["Star A", "Star B", "Planet", "Moon"],
        ),
        _tpl(
            "binary_p_planet_moon",
            [None, 0, 0, 2],
            ["star", "star", "planet", "moon"],
            [None, None, "P", None],
            "Binary star, P-type planet and moon",
            "A circumbinary planet has one moon.",
            ["Star A", "Star B", "Circumbinary planet", "Moon"],
        ),
        _tpl(
            "binary_two_s_planets",
            [None, 0, 0, 1],
            ["star", "star", "planet", "planet"],
            [None, None, "S", "S"],
            "Binary star with two S-type planets",
            "Each stellar component has one S-type planet.",
            ["Star A", "Star B", "Planet A", "Planet B"],
        ),
        _tpl(
            "binary_two_s_planets_one_moon",
            [None, 0, 0, 1, 2],
            ["star", "star", "planet", "planet", "moon"],
            [None, None, "S", "S", None],
            "Binary star, two S-type planets and one moon",
            "Each star has one S-type planet; one planet has a moon.",
            ["Star A", "Star B", "Planet A", "Planet B", "Moon"],
        ),
        _tpl(
            "binary_two_s_planets_same_star",
            [None, 0, 0, 0],
            ["star", "star", "planet", "planet"],
            [None, None, "S", "S"],
            "Binary star with two S-type planets around the same star",
            "Both planets orbit component A at different separations, for "
            "studying planet-planet gravitational interactions within one "
            "star's Hill sphere.",
            ["Star A", "Star B", "Inner planet", "Outer planet"],
        ),
        _tpl(
            "binary_two_p_planets",
            [None, 0, 0, 0],
            ["star", "star", "planet", "planet"],
            [None, None, "P", "P"],
            "Binary star with two P-type planets",
            "Two circumbinary planets orbit the binary barycenter at "
            "different distances, for studying planet-planet gravitational "
            "interactions between P-type orbits.",
            ["Star A", "Star B", "Inner circumbinary planet", "Outer circumbinary planet"],
        ),
        _tpl(
            "triple_star_flat",
            [None, 0, 0],
            ["star", "star", "star"],
            [None, None, None],
            "Triple star, wide companions",
            "Two stellar companions orbit the primary star.",
            ["Star A", "Star B", "Star C"],
        ),
        _tpl(
            "triple_star_chain",
            [None, 0, 1],
            ["star", "star", "star"],
            [None, None, None],
            "Nested triple star",
            "A close stellar binary is orbited hierarchically by a third star.",
            ["Star A", "Star B", "Star C"],
        ),
        _tpl(
            "triple_star_s_planet",
            [None, 0, 1, 0],
            ["star", "star", "star", "planet"],
            [None, None, None, "S"],
            "Triple star with S-type planet",
            "A nested triple-star system with one planet orbiting one component.",
            ["Star A", "Star B", "Star C", "Planet"],
        ),
        _tpl(
            "triple_star_s_planet_c",
            [None, 0, 1, 2],
            ["star", "star", "star", "planet"],
            [None, None, None, "S"],
            "Triple star with S-type planet around C",
            "A nested triple-star system with one planet orbiting the outer "
            "stellar component, Star C.",
            ["Star A", "Star B", "Star C", "Planet"],
        ),
        _tpl(
            "triple_star_s_planet_moon",
            [None, 0, 1, 0, 3],
            ["star", "star", "star", "planet", "moon"],
            [None, None, None, "S", None],
            "Triple star, S-type planet and moon",
            "A planet orbiting one stellar component has one moon.",
            ["Star A", "Star B", "Star C", "Planet", "Moon"],
        ),
        _tpl(
            "triple_star_two_s_planets",
            [None, 0, 1, 0, 1],
            ["star", "star", "star", "planet", "planet"],
            [None, None, None, "S", "S"],
            "Triple star with two S-type planets",
            "Two planets orbit two different stellar components.",
            ["Star A", "Star B", "Star C", "Planet A", "Planet B"],
        ),
    )

    _BY_KEY = {template.key: template for template in TEMPLATES}

    @classmethod
    def all(cls):
        """Return all semantic templates."""
        return cls.TEMPLATES

    @classmethod
    def by_size(cls, n_bodies):
        """Return templates with exactly ``n_bodies`` bodies."""
        return tuple(template for template in cls.TEMPLATES if template.n_bodies == n_bodies)

    @classmethod
    def keys(cls, n_bodies=None):
        """Return user-facing template keys, optionally filtered by body count."""
        templates = cls.TEMPLATES if n_bodies is None else cls.by_size(n_bodies)
        return tuple(template.key for template in templates)

    @classmethod
    def choices(cls, n_bodies=None):
        """Return scenario summaries for menus or parametrized tests."""
        templates = cls.TEMPLATES if n_bodies is None else cls.by_size(n_bodies)
        return tuple(
            {
                "key": template.key,
                "title": template.title,
                "description": template.description,
                "n_bodies": template.n_bodies,
                "body_types": template.body_types,
                "orbit_classes": template.orbit_classes,
            }
            for template in templates
        )

    @classmethod
    def get(cls, key):
        """Return one template by key."""
        try:
            return cls._BY_KEY[key]
        except KeyError as exc:
            raise ValueError(f"Unknown hierarchy template: {key}") from exc

    @classmethod
    def build(cls, key, masses, elements, G=1.0, names=None):
        """
        Build a ``HierarchicalSystem`` from a semantic template.

        ``elements`` may be a sequence with one entry per body, where
        ``elements[0]`` is ignored, or a dict keyed by body index. The
        system's ``generate()`` returns the bodies in the same order.
        """
        template = cls.get(key)
        cls.validate(template)

        n_bodies = template.n_bodies
        if len(masses) != n_bodies:
            raise ValueError(f"{key} requires {n_bodies} masses, got {len(masses)}")

        if names is None:
            names = template.default_names
        elif len(names) != n_bodies:
            raise ValueError(f"{key} requires {n_bodies} names, got {len(names)}")

        system = HierarchicalSystem(G=G, order="added")
        for body_idx in range(n_bodies):
            body_elements = None if body_idx == 0 else cls._body_elements(elements, body_idx)
            if template.body_types[body_idx] == "moon":
                cls._check_moon_hill_stability(system, template, body_idx, names, body_elements)
            system.add_body(
                names[body_idx],
                mass=masses[body_idx],
                parent_name=template.parent_name(body_idx, names),
                elements=body_elements,
            )
        return system

    @classmethod
    def initial_conditions(cls, key, masses, elements=None, G=1.0, names=None):
        """
        Build the hierarchy and return the N-body initial condition vectors.

        Returns
        -------
        v_init : ndarray, shape (6*N,)
            Cartesian state packed as ``[x,y,z,vx,vy,vz]`` per body.
        p_init : ndarray, shape (1+N,)
            N-body parameter vector ``[G, m0, m1, ...]``.
        nodes : list
            Hierarchy nodes in the same order. It is that of the template
            (``masses``, ``elements``) everywhere.
        """
        if elements is None:
            elements = cls.default_elements(key, masses=masses)
        system = cls.build(key, masses, elements, G=G, names=names)
        return system.generate()

    @classmethod
    def make_nbody_solver(
        cls,
        key,
        *,
        physics="newtonian",
        use_numba=None,
        oblateness=None,
        forces=None,
        tolrel=1e-12,
        tolabs=1e-12,
        maxord=32,
        minord=8,
        nordinc=5,
        defect_error_control=False,
        stepsize_controller="original",
        order_rule="jorba-zou",
    ):
        """
        Create a ``TidesSolver`` configured for the selected hierarchy.

        ``order_rule`` is passed to ``TidesSolver`` (``"jorba-zou"`` or the C
        TIDES ``"tides"``; see its docstring). The solver integrates
        barycentric coordinates; ``solve_nbody``/``solve_hierarchy`` can
        integrate Jacobi coordinates instead (``coordinates="jacobi"``),
        which need the masses and elements and so are not offered here (see
        exotides/jacobi.py to build such a solver directly).

        ``physics`` selects the Taylor-series generator: ``"newtonian"``
        (default, ``nbody_mincseries``), ``"pn"`` (``nbody_pn_mincseries``,
        the pairwise "dominant mass" 1PN correction -- see
        ``exotides/relativity.py``) or ``"eih"`` (``eih_mincseries``, the
        full 1PN Einstein-Infeld-Hoffmann equations, valid for any mass
        ratio -- also in ``exotides/relativity.py``). ``"pn"`` and ``"eih"`` require one extra trailing
        parameter (the speed of light) appended to ``p_init``; see
        ``solve_nbody``'s ``speed_of_light`` argument for the convenience
        wrapper, or append it yourself via
        ``exotides.relativity.append_pn_params`` when calling this solver
        directly. The hierarchy only defines the initial barycentric state
        and the mass parameter vector -- it's the same for every physics
        choice.

        ``oblateness`` makes some bodies oblate (zonal harmonics J2, J3, ...), e.g.
        ``{1: {"J2": 1e-3, "radius": 5e-4, "i": 0.4, "lan": 0.0}}`` -- see
        exotides/zonal.py for the model, the keys and the parameter layout.
        It works with every ``physics`` choice (the zonal terms are added to
        the Newtonian, pairwise-1PN or EIH accelerations) through the
        generator of ``exotides.zonal.make_zonal_mincseries``. When calling this
        solver directly, append its block to ``p_init`` with
        ``exotides.zonal.append_zonal_params``, after the speed of light if any
        (``solve_nbody`` does both for you).

        ``forces`` adds user-defined accelerations (a sequence of
        ``exotides.forces.Force``), with any ``physics`` and ``oblateness``;
        their parameters go at the end of ``p_init``
        (``exotides.forces.append_force_params``, done by ``solve_nbody``).

        ``use_numba``: ``None`` auto-detects (the default), ``True``/``False``
        force the compiled or pure-Python core, and ``"scalar"``/
        ``"vectorized"`` one of the two versions of the compiled one, which
        give the same results (see ``nbody_mincseries`` and
        ``make_mincseries``). Plain Newtonian gravity uses
        the hand-written ``nbody_mincseries`` (and its Numba core); every
        other combination (``physics="pn"``/``"eih"``, ``oblateness``,
        ``forces``) uses the generator of
        ``exotides.forces.make_nbody_mincseries``, compiled by the Numba tape
        interpreter of exotides/generic/_fast_tape.py.

        This returns a plain ``TidesSolver`` -- there's no ``is_mpfr``
        parameter here (or on ``solve_nbody``): that's the one thing
        ``TidesSolver`` itself owns (see its docstring), so to run the
        result at arbitrary precision, just set the attribute on what this
        returns before calling ``.solve()``::

            solver = HierarchicalSystemTemplates.make_nbody_solver(key)
            solver.is_mpfr = True
            t_hist, states = solver.solve(v_init, p_init, tini=0.0, tend=tend, dt=dt)

        Numba can't JIT-compile ``gmpy2.mpfr`` state, so combining
        ``use_numba=True`` here with ``is_mpfr = True`` afterward fails --
        ``nbody_mincseries`` raises ``ValueError`` once ``solve()`` actually
        calls it with mpfr state.
        """
        if physics not in _PHYSICS_GENERATORS:
            raise ValueError(f"Unknown physics: {physics!r} (expected one of {sorted(_PHYSICS_GENERATORS)})")

        template = cls.get(key)
        relativity = physics if physics in _RELATIVISTIC else None
        forces = tuple(forces or ())
        oblate = zonal_structure(oblateness or (), template.n_bodies)
        extra_params = ((1 if relativity else 0) + zonal_param_count(oblate)
                        + sum(force.n_params for force in forces))
        if relativity is None and not oblate and not forces:
            mincseries_func = nbody_mincseries
            if use_numba is not None:
                mincseries_func = functools.partial(mincseries_func, use_numba=use_numba)
        else:
            mincseries_func = make_nbody_mincseries(
                template.n_bodies, relativity=relativity, oblate=oblate,
                forces=forces, use_numba=use_numba,
            )
        return TidesSolver(
            mincseries_func=mincseries_func,
            nvar=6 * template.n_bodies,
            npar=1 + template.n_bodies + extra_params,
            tolrel=tolrel,
            tolabs=tolabs,
            maxord=maxord,
            minord=minord,
            nordinc=nordinc,
            defect_error_control=defect_error_control,
            stepsize_controller=stepsize_controller,
            order_rule=order_rule,
        )

    @classmethod
    def _mpfr_system(cls, key, masses, elements, G, names):
        """
        ``build`` with every input converted to ``gmpy2.mpfr`` at the current
        precision, so that the initial conditions carry all its digits. Floats
        are read as the decimals they print as (``exotides.core.to_mpfr``).
        The default elements are the float64 ones, whatever the precision.
        """
        if elements is None:
            elements = cls.default_elements(key, masses=[float(m) for m in masses])
        items = elements.items() if isinstance(elements, dict) else enumerate(elements)
        converted = {
            idx: None if el is None else {name: to_mpfr(value) for name, value in el.items()}
            for idx, el in items
        }
        return cls.build(key, [to_mpfr(m) for m in masses], converted, G=to_mpfr(G), names=names)

    @classmethod
    def _build_system(cls, key, masses, elements, G, names, oblateness, mpfr_inputs):
        """``(system, oblateness)``, in ``gmpy2.mpfr`` with ``mpfr_inputs`` (spin axes included)."""
        if not mpfr_inputs:
            if elements is None:
                elements = cls.default_elements(key, masses=masses)
            return cls.build(key, masses, elements, G=G, names=names), oblateness
        if oblateness:
            oblateness = {
                idx: {name: [to_mpfr(x) for x in value] if name == "axis" else to_mpfr(value)
                      for name, value in spec.items()}
                for idx, spec in oblateness.items()
            }
        return cls._mpfr_system(key, masses, elements, G, names), oblateness

    @classmethod
    def _run_template(cls, key, masses, *, tini, tend, dt, times, precision, is_mpfr, tolrel, tolabs, maxord, **options):
        """``solve_nbody`` and ``solve_hierarchy``: the run built by ``_build_nbody_run``, in any precision."""
        is_mpfr = resolve_precision(precision, is_mpfr)
        is_dd = precision == "dd"
        if is_dd and options["use_numba"] is False:
            raise ValueError("precision='dd' is compiled with Numba: use_numba=False is not possible")
        if is_dd and isinstance(options["use_numba"], str):
            raise ValueError(f"use_numba={options['use_numba']!r} picks a double precision core: "
                             "it is not possible with precision='dd'")
        default_tol = 1e-30 if is_dd else 1e-12
        with dd_context() if is_dd else nullcontext():
            high = precision in ("dd", "mpfr")
            v_init, p_init, nodes, solver, to_solver, to_output = cls._build_nbody_run(
                key, masses, tolrel=default_tol if tolrel is None else tolrel,
                tolabs=default_tol if tolabs is None else tolabs,
                maxord=(60 if is_dd else 32) if maxord is None else maxord, mpfr_inputs=high, **options)
            solver.precision, solver.is_mpfr = precision, is_mpfr
            if high:
                tini, tend, dt = to_mpfr(tini), to_mpfr(tend), to_mpfr(dt)
                times = None if times is None else [to_mpfr(t) for t in times]
            elif is_mpfr:
                # Convert first, as TidesSolver itself would, so that a change
                # of coordinates is made at the working precision.
                v_init = np.array([to_mpfr(x) for x in v_init], dtype=object)
            grid = dict(tend=tend, dt=dt) if times is None else dict(times=times)
            t_hist, states = solver.solve(to_solver(v_init), p_init, tini=tini, **grid)
            return t_hist, to_output(states), p_init, nodes

    @classmethod
    def _check_physics(cls, key, masses, physics, speed_of_light, names=None, stacklevel=3):
        """Raise for an invalid ``physics``, and warn if "pn" is a poor model for the masses."""
        if physics not in _PHYSICS_GENERATORS:
            raise ValueError(f"Unknown physics: {physics!r} (expected one of {sorted(_PHYSICS_GENERATORS)})")
        if physics in _RELATIVISTIC and speed_of_light is None:
            raise ValueError(f"physics={physics!r} requires speed_of_light")
        if physics == "pn":
            # The names used in the system (and in any figure legend).
            names = names if names is not None else cls.get(key).default_names
            warn_pn_quality(masses, names=names, system_label=key, stacklevel=stacklevel)

    @staticmethod
    def _append_physics_params(p_init, physics, speed_of_light, oblateness, forces):
        """``[G, masses]`` followed by the parameters of everything else, in the order of exotides/forces.py."""
        n_bodies = len(p_init) - 1
        if physics in _RELATIVISTIC:
            p_init = append_pn_params(p_init, speed_of_light)
        if oblateness:
            p_init = append_zonal_params(p_init, oblateness, n_bodies=n_bodies)
        return append_force_params(p_init, forces) if forces else p_init

    @classmethod
    def _build_nbody_run(
        cls,
        key,
        masses,
        *,
        elements=None,
        G=1.0,
        names=None,
        physics="newtonian",
        use_numba=None,
        speed_of_light=None,
        oblateness=None,
        forces=None,
        tolrel=1e-12,
        tolabs=1e-12,
        maxord=32,
        minord=8,
        nordinc=5,
        defect_error_control=False,
        stepsize_controller="original",
        order_rule="jorba-zou",
        coordinates="barycentric",
        mpfr_inputs=False,
    ):
        """
        Shared prep for ``solve_nbody``/``solve_hierarchy``: initial
        conditions plus a configured (but not yet run) ``TidesSolver`` --
        everything both need except how to call ``.solve()``, which
        differs only in ``precision`` and ``is_mpfr`` (``TidesSolver``-only,
        see ``make_nbody_solver``). With ``mpfr_inputs`` the initial conditions
        are computed in ``gmpy2.mpfr`` (see ``_mpfr_system``).

        Returns
        -------
        v_init, p_init, nodes, solver, to_solver, to_output
            ``to_solver`` turns the barycentric ``v_init`` into the initial
            state in the integration coordinates and ``to_output`` turns the
            solver's states back into barycentric ones (both the identity
            for ``coordinates="barycentric"``).
        """
        template = cls.get(key)
        print(f"Hierarchical system: {template.key} ({template.title})")

        if coordinates not in COORDINATES:
            raise ValueError(f"coordinates must be one of {COORDINATES}, got {coordinates!r}")
        cls._check_physics(key, masses, physics, speed_of_light, names, stacklevel=6)

        system, oblateness = cls._build_system(key, masses, elements, G, names, oblateness, mpfr_inputs)
        v_init, p_init, nodes = system.generate()
        p_init = cls._append_physics_params(p_init, physics, speed_of_light, oblateness, forces)

        settings = dict(tolrel=tolrel, tolabs=tolabs, maxord=maxord, minord=minord, nordinc=nordinc,
                        defect_error_control=defect_error_control,
                        stepsize_controller=stepsize_controller, order_rule=order_rule)
        if coordinates == "jacobi":
            # Jacobi vectors of the same binary tree of subsystems that
            # placed the bodies, each with its own error-control group.
            transform = JacobiTransform.from_system(system, nodes)
            relativity = physics if physics in _RELATIVISTIC else None
            forces = tuple(forces or ())
            oblate = zonal_structure(oblateness or (), template.n_bodies)
            if relativity is None and not oblate and not forces:
                series = make_jacobi_mincseries(transform, use_numba=use_numba)
            else:
                # Traced generator (exotides.forces.jacobi_nbody_rhs), with
                # the same parameters as the barycentric one.
                series = make_nbody_mincseries(
                    template.n_bodies, relativity=relativity, oblate=oblate,
                    forces=forces, use_numba=use_numba, orbits=transform.orbits,
                )
            solver = TidesSolver(mincseries_func=series, nvar=6 * template.n_bodies, npar=len(p_init),
                                 error_groups=transform.error_groups(), **settings)
            return v_init, p_init, nodes, solver, transform.to_jacobi, transform.to_barycentric

        solver = cls.make_nbody_solver(key, physics=physics, use_numba=use_numba,
                                       oblateness=oblateness, forces=forces, **settings)
        identity = lambda states: states  # noqa: E731
        return v_init, p_init, nodes, solver, identity, identity

    @classmethod
    def solve_nbody(
        cls,
        key,
        masses,
        *,
        elements=None,
        G=1.0,
        names=None,
        tini=0.0,
        tend=10.0,
        dt=0.1,
        physics="newtonian",
        use_numba=None,
        speed_of_light=None,
        oblateness=None,
        forces=None,
        tolrel=None,
        tolabs=None,
        maxord=None,
        minord=8,
        nordinc=5,
        defect_error_control=False,
        stepsize_controller="original",
        order_rule="jorba-zou",
        coordinates="barycentric",
        precision=None,
        times=None,
    ):
        """
        Build and integrate one hierarchy as an N-body problem.

        ``precision`` selects the arithmetic:

        - ``None`` (default) or ``"double"``: float64 (``None`` follows
          ``gmpy2.mpfr`` inputs if there are any).
        - ``"dd"``: double-double, ~32 digits, compiled with Numba
          (``exotides.integrators.doubledouble``), with any ``physics``,
          ``oblateness`` and ``coordinates``. User ``forces`` may use
          ``+ - * /`` and integer or half-integer powers.
        - ``"mpfr"``: ``gmpy2`` at the precision of its current context
          (``gmpy2.get_context().precision``), with every option.

        With ``"dd"`` and ``"mpfr"`` the masses, elements, ``G`` and times are
        read as the decimals written (0.1 is 1/10) and the initial conditions
        are computed in ``mpfr`` too, so both solve the same problem; times,
        states and ``p_init`` come back as ``gmpy2.mpfr`` (128 bits for
        ``"dd"``) and both need gmpy2. Set ``gmpy2.get_context().precision``
        to at least 128 before computing with double-double results:
        operations are rounded to the context's precision, 53 bits by default.

        ``times`` gives the output times one by one, in order, instead of
        ``tend`` and ``dt`` (which are then not used): the states returned
        are those at these times only (``TidesSolver.solve``).

        ``tolrel``, ``tolabs`` and ``maxord`` default to 1e-12, 1e-12 and 32,
        and to 1e-30, 1e-30 and 60 with ``"dd"``. With ``"mpfr"`` they must be
        chosen to match the precision.

        ``coordinates="jacobi"`` integrates the hierarchical Jacobi vectors
        of the system (exotides/jacobi.py) -- the barycentre and the
        relative vector of every orbit of the hierarchy -- with one
        error-control group per vector, so that a tight inner orbit is
        integrated on its own scale instead of as the difference of two
        large barycentric vectors. The returned states are converted back
        to barycentric coordinates either way. Any ``physics``,
        ``oblateness`` and ``forces`` can be combined with it: the pair
        separations come from the Jacobi vectors, the Newtonian part is
        applied pair by pair, and the other terms are computed for the
        bodies and mapped to the Jacobi vectors
        (``exotides.forces.jacobi_nbody_rhs``). In a triple with an inner
        binary 800 times faster than the outer orbit, at tolerance 1e-15, it
        conserves the energy 20 times better than ``"barycentric"``, the
        default. ``order_rule`` is passed to ``TidesSolver``.

        ``physics="pn"`` adds the pairwise "dominant mass" 1PN correction
        (``exotides/relativity.py``) and ``physics="eih"`` uses the full 1PN
        Einstein-Infeld-Hoffmann equations instead (also in ``exotides/relativity.py``;
        valid for comparable masses, but slower). Both require
        ``speed_of_light`` (in the same length/time units as everything
        else -- there's no universal default since ``G`` itself is a free
        unit choice here).

        ``oblateness`` makes some bodies oblate (J2, J3, ...), keyed by body index
        like ``masses`` and ``elements``, with any ``physics`` -- see ``make_nbody_solver``
        and exotides/zonal.py. The returned ``p_init`` then ends with their
        block (after the speed of light, if any).

        ``forces`` adds user accelerations (``exotides.forces.Force``),
        whose functions receive and return the bodies in the order of
        ``masses``. The states, ``p_init`` and ``nodes`` returned follow it
        too.

        ``use_numba`` picks whether the series are computed in compiled code
        (``None`` auto-detects; ``"scalar"`` or ``"vectorized"`` picks one of
        its two versions; see ``make_nbody_solver``).

        A single-body template is integrated like any other: the lone body
        stays at rest, an equilibrium that ``TidesSolver`` follows exactly.

        Returns
        -------
        t_hist, states, p_init, nodes
            ``states`` has shape ``(len(t_hist), 6*N)`` and can be unpacked
            with ``exotides.nbody.unpack_state``.
        """
        return cls._run_template(
            key, masses, elements=elements, G=G, names=names, tini=tini, tend=tend, dt=dt, times=times,
            precision=precision, is_mpfr=None, physics=physics, use_numba=use_numba,
            speed_of_light=speed_of_light, oblateness=oblateness, forces=forces,
            tolrel=tolrel, tolabs=tolabs, maxord=maxord, minord=minord, nordinc=nordinc,
            defect_error_control=defect_error_control, stepsize_controller=stepsize_controller,
            order_rule=order_rule, coordinates=coordinates,
        )

    @classmethod
    def solve_hierarchy(
        cls,
        key,
        masses,
        *,
        elements=None,
        G=1.0,
        names=None,
        tini=0.0,
        tend=10.0,
        dt=0.1,
        is_mpfr=None,
        physics="newtonian",
        use_numba=None,
        speed_of_light=None,
        oblateness=None,
        forces=None,
        tolrel=None,
        tolabs=None,
        maxord=None,
        minord=8,
        nordinc=5,
        defect_error_control=False,
        stepsize_controller="original",
        order_rule="jorba-zou",
        coordinates="barycentric",
        precision=None,
        times=None,
    ):
        """
        Like ``solve_nbody`` (built from the same ``_build_nbody_run``, in
        turn built from ``initial_conditions``/``make_nbody_solver``), but
        also accepts ``is_mpfr``, the older switch: ``is_mpfr=True`` converts
        initial conditions computed in float64, while ``precision="mpfr"``
        computes them in ``mpfr``. Every other argument, ``precision``
        included, is documented in ``solve_nbody``.

        ``is_mpfr`` is passed straight to the ``TidesSolver`` built here
        (set as its ``is_mpfr`` attribute before ``.solve()`` is called --
        see ``make_nbody_solver``, which has none of its own): ``None``
        (default) auto-detects, ``True``/``False`` force arbitrary/double
        precision.

        Returns
        -------
        t_hist, states, p_init, nodes
            ``states`` has shape ``(len(t_hist), 6*N)`` and can be unpacked
            with ``exotides.nbody.unpack_state``.
        """
        return cls._run_template(
            key, masses, elements=elements, G=G, names=names, tini=tini, tend=tend, dt=dt, times=times,
            precision=precision, is_mpfr=is_mpfr, physics=physics, use_numba=use_numba,
            speed_of_light=speed_of_light, oblateness=oblateness, forces=forces,
            tolrel=tolrel, tolabs=tolabs, maxord=maxord, minord=minord, nordinc=nordinc,
            defect_error_control=defect_error_control, stepsize_controller=stepsize_controller,
            order_rule=order_rule, coordinates=coordinates,
        )

    @classmethod
    def validate(cls, template):
        """Validate semantic limits and parent-child type rules."""
        if template.parents[0] is not None or template.body_types[0] != "star":
            raise ValueError(f"{template.key}: body 0 must be the root star")

        if template.count_type("star") > MAX_STARS:
            raise ValueError(f"{template.key}: too many stars")
        if template.count_type("planet") > MAX_PLANETS:
            raise ValueError(f"{template.key}: too many planets")
        if template.count_type("moon") > MAX_MOONS:
            raise ValueError(f"{template.key}: too many moons")

        planet_parents = []
        for body_idx in range(1, template.n_bodies):
            parent_idx = template.parents[body_idx]
            if parent_idx is None or parent_idx >= body_idx:
                raise ValueError(f"{template.key}: invalid parent for body {body_idx}")

            body_type = template.body_types[body_idx]
            parent_type = template.body_types[parent_idx]
            orbit_class = template.orbit_classes[body_idx]

            if body_type == "star" and parent_type != "star":
                raise ValueError(f"{template.key}: stars must orbit stars")
            if body_type == "planet":
                if parent_type != "star":
                    raise ValueError(f"{template.key}: planets must orbit stars or stellar subsystems")
                if orbit_class not in {"S", "P"}:
                    raise ValueError(f"{template.key}: planets must be marked as S or P")
                if orbit_class == "P" and not cls._has_binary_subsystem(template, parent_idx):
                    raise ValueError(f"{template.key}: P-type planets require a binary-star subsystem")
                planet_parents.append(parent_idx if orbit_class == "S" else f"P:{parent_idx}")
            if body_type == "moon" and parent_type != "planet":
                raise ValueError(f"{template.key}: moons must orbit planets")

        # No further restriction on top of the per-planet checks above: two
        # S-type planets may share a star (binary_two_s_planets_same_star),
        # orbit different stars (binary_two_s_planets), or both be P-type
        # circumbinary planets (binary_two_p_planets) -- the ordering by
        # semi-major axis in HierarchicalSystem._build_subsystems handles
        # every combination correctly.

        return True

    @staticmethod
    def _has_binary_subsystem(template, parent_idx):
        if template.body_types[parent_idx] != "star":
            return False
        for idx, body_type in enumerate(template.body_types):
            if idx != parent_idx and body_type == "star" and template.parents[idx] == parent_idx:
                return True
        return False

    @staticmethod
    def _default_semi_major_axis(template, idx, base_a):
        """The ``a`` that ``default_elements`` assigns to body ``idx`` (order-independent)."""
        body_type = template.body_types[idx]
        orbit_class = template.orbit_classes[idx]
        count = sum(1 for j in range(1, idx + 1) if template.body_types[j] == body_type)
        if body_type == "star":
            return base_a * (8.0 + 5.0 * count)
        if body_type == "planet" and orbit_class == "P":
            return base_a * (25.0 + 5.0 * (count - 1))
        if body_type == "planet":
            return base_a * (1.0 + 0.2 * count)
        return None  # moons don't gate anyone else's ordering

    @staticmethod
    def _check_moon_hill_stability(system, template, body_idx, names, moon_elements):
        """Warn about a moon whose orbit reaches outside its planet's Hill sphere."""
        planet_idx = template.parents[body_idx]
        star_idx = template.parents[planet_idx]
        planet_node = system.nodes[names[planet_idx]]
        star_node = system.nodes[names[star_idx]]

        # Same ordering rule as HierarchicalSystem._build_subsystems(): the
        # mass interior to the planet's orbit is its parent star's own mass
        # plus any *other* sibling that orbits closer in (e.g. the other
        # star of a binary tighter than the planet's own orbit) -- a wider
        # sibling is an external perturber and is excluded. (Bodies bound to
        # those siblings are neglected here, which is fine for a warning.)
        planet_a = planet_node.elements["a"]
        central_mass = star_node.mass + sum(
            sibling.mass for sibling in star_node.children
            if sibling is not planet_node and sibling.elements["a"] < planet_a
        )

        r_hill = planet_a * (planet_node.mass / (3.0 * central_mass)) ** (1.0 / 3.0)
        a_moon = moon_elements["a"]
        if a_moon > MOON_HILL_FRACTION * r_hill:
            warnings.warn(
                f"{template.key}: moon semi-major axis {a_moon:g} exceeds "
                f"{MOON_HILL_FRACTION:g} * Hill radius ({r_hill:g}) of parent planet "
                f"'{names[planet_idx]}'; the orbit is unlikely to be stable against "
                "stellar perturbation",
                stacklevel=2,
            )

    @staticmethod
    def _body_elements(elements, body_idx):
        if isinstance(elements, dict):
            try:
                return elements[body_idx]
            except KeyError as exc:
                raise ValueError(f"Missing orbital elements for body {body_idx}") from exc
        try:
            body_elements = elements[body_idx]
        except IndexError as exc:
            raise ValueError(f"Missing orbital elements for body {body_idx}") from exc
        if body_elements is None:
            raise ValueError(f"Missing orbital elements for body {body_idx}")
        return body_elements

    @classmethod
    def default_elements(cls, key, masses=None, base_a=1.0, eccentricity=0.01):
        """
        Generate simple default elements for smoke tests.

        S-type planets use planetary-scale semi-major axes. P-type planets are
        placed outside the binary. Moons are placed at
        ``_DEFAULT_MOON_HILL_FRACTION`` of their parent planet's Hill radius,
        comfortably under the hard limit enforced by ``build()``.

        ``masses`` should match the ``masses`` that will be passed to
        ``build``/``initial_conditions``/``solve_nbody``; it is only needed to
        size moon orbits correctly. If omitted, it defaults to the same
        star=1.0 / planet-or-moon=1e-4 convention used throughout this
        module's smoke tests.
        """
        template = cls.get(key)
        if masses is None:
            masses = [1.0 if body_type == "star" else 1.0e-4 for body_type in template.body_types]

        elements = {0: None}
        type_counts = {"star": 0, "planet": 0, "moon": 0}

        for body_idx in range(1, template.n_bodies):
            body_type = template.body_types[body_idx]
            orbit_class = template.orbit_classes[body_idx]
            type_counts[body_type] += 1
            count = type_counts[body_type]

            if body_type == "star":
                a = base_a * (8.0 + 5.0 * count)
                inc = 0.2 * count
            elif body_type == "planet" and orbit_class == "P":
                a = base_a * (25.0 + 5.0 * (count - 1))
                inc = 0.08
            elif body_type == "planet":
                a = base_a * (1.0 + 0.2 * count)
                inc = 0.03 * count
            else:
                planet_idx = template.parents[body_idx]
                star_idx = template.parents[planet_idx]
                a_planet = elements[planet_idx]["a"]
                # Same ordering rule as
                # HierarchicalSystem._build_subsystems(): include a sibling
                # of the planet only if its own orbit is interior to the planet's
                # (smaller "a") -- e.g. the other star in a binary, for a
                # wide P-type planet; a narrower S-type planet excludes it.
                central_mass = masses[star_idx] + sum(
                    masses[sibling_idx]
                    for sibling_idx, parent_idx in enumerate(template.parents)
                    if parent_idx == star_idx
                    and sibling_idx != planet_idx
                    and cls._default_semi_major_axis(template, sibling_idx, base_a) < a_planet
                )
                r_hill = a_planet * (masses[planet_idx] / (3.0 * central_mass)) ** (1.0 / 3.0)
                a = _DEFAULT_MOON_HILL_FRACTION * r_hill
                inc = 0.05

            elements[body_idx] = {
                "a": a,
                "e": eccentricity,
                "i": inc,
                "lan": 0.1 * body_idx,
                "aop": 0.2 * body_idx,
                "ta": 0.3 * body_idx,
            }
        return elements
