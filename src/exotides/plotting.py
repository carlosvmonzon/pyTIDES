"""
exotides/plotting.py

Plotting helpers for the N-body examples and the hierarchy-template
catalog (exotides/hierarchy.py).

Contents
--------
- save_figure            - save a figure under a per-example ``figures/``
                            subfolder.
- plot_orbit / animate_orbit
                         - static/animated trajectory of one solved N-body
                           system, positions relative to a chosen body or
                           (by default) the mass-weighted center of mass. 3D,
                           unless every orbit is coplanar, in which case a 2D
                           (x, y) plot is used instead. ``body_indices``
                           restricts which bodies are actually drawn (e.g.
                           just an inner orbit within a wider hierarchy).
- plot_orbital_elements  - one body's osculating (a, e, i) vs. time, measured
                           against its correct (possibly multi-body, see the
                           Jacobi-ordering note in README.md) reference frame.
- plot_hierarchy         - plot_orbit/animate_orbit bundle for an already-solved
                           hierarchy-template system (relative to its root
                           star, body 0) -- the plotting half of
                           exotides.hierarchy.HierarchicalSystemTemplates.
                           solve_hierarchy's solve half.
- plot_pn_comparison     - side-by-side Newtonian vs. 1PN relative orbit and
                           pericenter-precession comparison for any catalog
                           template (exotides/relativity.py).
- plot_chaos_indicators  - mean MEGNO and finite-time Lyapunov exponent of one
                           or several orbits (exotides/analysis/variational.py).
- plot_stability_map     - map of an indicator over two parameters, from the
                           output of exotides.analysis.ensemble.megno_ensemble.
- plot_secular_evolution - eccentricity and mutual inclination of two nested
                           orbits, averaged and/or osculating
                           (exotides/analysis/secular.py).
- plot_energy_error      - relative energy error of several runs, to compare
                           coordinates, integrators or precisions.
- plot_close_approach    - 1 - e of a binary integrated by
                           CloseApproachIntegrator, with the intervals in which
                           it was regularised.

The last five plot results already computed and never integrate.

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

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

from .core import as_float64, state_context
from .nbody import unpack_state
from .orbital import cartesian_to_keplerian


# Cap on points drawn per fading trail segment in animate_orbit -- plenty
# dense for a smooth-looking curve regardless of how fine the underlying
# solve dt is (see animate_orbit's set_trail). Cheap to render even at
# several hundred segments per body per frame, so err on the high side --
# a low cap is what produces a visibly faceted/polygonal curve when the
# trail window spans many periods of a fast orbit.
_MAX_TRAIL_POINTS = 600


def save_figure(fig, filename: str, output_dir: str | Path | None = None) -> Path:
    """Save a matplotlib figure inside a dedicated figures subfolder.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    filename : str
        File name to use for the output image.
    output_dir : str | Path | None
        Base directory where the figures folder will be created. If None,
        the current working directory is used.
    """
    # Keep all figures in one folder, so the examples do not depend on the
    # directory they are run from.
    base_dir = Path(output_dir) if output_dir is not None else Path.cwd()
    figures_dir = base_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    output_path = figures_dir / filename
    fig.savefig(output_path)
    return output_path


def _is_coplanar(rel_positions: np.ndarray, rtol: float = 1e-9) -> bool:
    """True if every body's z-coordinate is negligible next to the x/y spread.

    Used to pick a 2D (x, y) plot over a 3D one for hierarchies whose
    orbits all share a common plane (e.g. all inclinations zero) -- a 3D
    axes box only adds visual clutter (foreshortening, an unused z-axis)
    when the trajectories are flat.
    """
    xy_extent = float(np.max(np.abs(rel_positions[:, :, :2]))) or 1.0
    z_extent = float(np.max(np.abs(rel_positions[:, :, 2])))
    return z_extent <= rtol * xy_extent


def _reference_positions(positions: np.ndarray, nodes, ref_idx: int | None) -> np.ndarray:
    """Per-frame reference point to plot ``positions`` relative to, shape ``(T, 1, 3)``.

    ``ref_idx=None`` uses the mass-weighted center of mass of all bodies
    (masses read from ``node.mass``); an integer uses that body's position.
    """
    if ref_idx is None:
        masses = np.array([float(node.mass) for node in nodes])
        return np.average(positions, axis=1, weights=masses)[:, None, :]
    return positions[:, ref_idx : ref_idx + 1, :]


def _hierarchy_axes(rel_positions: np.ndarray, title: str, coplanar: bool, min_extent: float = 0.0):
    extent = max(float(np.max(np.abs(rel_positions))), min_extent) * 1.05 or 1.0

    fig = plt.figure(figsize=(6, 6))
    if coplanar:
        ax = fig.add_subplot(111)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
    else:
        ax = fig.add_subplot(111, projection="3d")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_zlim(-extent, extent)
        ax.view_init(elev=22, azim=35)
    return fig, ax


def _draw_escape_sphere(ax, radius: float, coplanar: bool):
    """Sphere of the given radius around the origin of the plot (its circular section in 2D)."""
    style = dict(color="0.4", lw=1.2, ls="--", label=f"escape radius = {radius:.4g}")
    angle = np.linspace(0.0, 2.0 * np.pi, 361)
    if coplanar:
        ax.plot(radius * np.cos(angle), radius * np.sin(angle), **style)
        return
    ax.plot(radius * np.cos(angle), radius * np.sin(angle), np.zeros_like(angle), **style)
    azimuth, polar = np.meshgrid(np.linspace(0.0, 2.0 * np.pi, 25), np.linspace(0.0, np.pi, 13))
    ax.plot_wireframe(
        radius * np.sin(polar) * np.cos(azimuth), radius * np.sin(polar) * np.sin(azimuth),
        radius * np.cos(polar), color="0.4", lw=0.4, alpha=0.3,
    )


def plot_orbit(
    key: str,
    title: str,
    states: np.ndarray,
    nodes,
    output_dir: str | Path | None = None,
    *,
    ref_idx: int | None = None,
    body_indices=None,
) -> Path:
    """Save a static trajectory plot of one solved N-body system.

    Positions are plotted relative to ``nodes[ref_idx]``. If ``ref_idx`` is
    None (the default), the reference is the mass-weighted center of mass of
    all bodies (masses read from ``node.mass``), computed frame by frame so
    it absorbs any center-of-mass drift instead of leaving the system
    sliding across the frame -- the natural choice for a system with no
    hierarchy root. ``ref_idx`` is always resolved against the *full*
    ``nodes``/``states``, even if ``body_indices`` excludes it from being
    drawn.

    ``body_indices``, if given, restricts which bodies are actually drawn
    (e.g. ``[1]`` to plot only the inner orbit of a hierarchical triple,
    dropping a much wider outer companion that would otherwise dominate the
    axis scale) -- indices are into the original, full ``nodes``, not the
    drawn subset.

    Saved as a 2D (x, y) plot -- ``{key}_2d.png`` -- when every drawn orbit
    is coplanar (see ``_is_coplanar``), otherwise as a 3D plot --
    ``{key}_3d.png``.
    """
    positions, _ = unpack_state(states)
    positions = as_float64(positions)
    rel_positions = positions - _reference_positions(positions, nodes, ref_idx)
    if body_indices is not None:
        rel_positions = rel_positions[:, body_indices, :]
        nodes = [nodes[i] for i in body_indices]
    x = rel_positions[:, :, 0]
    y = rel_positions[:, :, 1]
    z = rel_positions[:, :, 2]
    coplanar = _is_coplanar(rel_positions)

    fig, ax = _hierarchy_axes(rel_positions, title, coplanar)
    colors = plt.cm.tab10(np.linspace(0, 1, len(nodes)))
    for body_idx, node in enumerate(nodes):
        if coplanar:
            ax.plot(x[:, body_idx], y[:, body_idx], lw=1.0, color=colors[body_idx], label=node.name)
            ax.scatter(x[-1, body_idx], y[-1, body_idx], color=colors[body_idx], s=30)
        else:
            ax.plot(x[:, body_idx], y[:, body_idx], z[:, body_idx], lw=1.0, color=colors[body_idx], label=node.name)
            ax.scatter(x[-1, body_idx], y[-1, body_idx], z[-1, body_idx], color=colors[body_idx], s=30)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    suffix = "2d" if coplanar else "3d"
    output_path = save_figure(fig, f"{key}_{suffix}.png", output_dir=output_dir)
    plt.close(fig)
    return output_path


def animate_orbit(
    key: str,
    title: str,
    states: np.ndarray,
    nodes,
    output_dir: str | Path | None = None,
    *,
    frame_count: int = 200,
    fps: int = 30,
    ref_idx: int | None = None,
    body_indices=None,
    trail_frames: int | None = None,
    escape_radius: float | None = None,
    marks=(),
    hold_frames: int = 0,
    legend_loc: str = "upper right",
) -> Path:
    """Save a GIF animation of one solved N-body system.

    Positions are plotted relative to ``nodes[ref_idx]``. If ``ref_idx`` is
    None (the default), the reference is the mass-weighted center of mass of
    all bodies (masses read from ``node.mass``), computed frame by frame --
    see ``plot_orbit`` for why. ``body_indices`` restricts which bodies are
    drawn -- see ``plot_orbit`` (same convention: indices into the full,
    original ``nodes``). Saved as a 2D (x, y) animation -- ``{key}_2d.gif``
    -- when every drawn orbit is coplanar (see ``_is_coplanar``), otherwise
    as a 3D animation -- ``{key}_3d.gif``.

    ``fps`` controls playback speed (lower = slower). ``trail_frames``, if
    given, keeps only the last N *animation* frames (out of ``frame_count``,
    not raw trajectory points) behind each body, fading from transparent
    (oldest) to fully opaque (current position) -- a "comet tail" instead
    of the default trail that keeps the entire history from t=0 onward.

    ``escape_radius``, if given, draws a fixed sphere of that radius (a
    circle in 2D) around the reference point. It is only drawn: no body is
    removed from the integration, and a body outside it may still be bound.

    ``marks`` is a list of ``(state_index, body_index, label)``: a symbol
    that appears where that body is at ``states[state_index]``, when the
    animation gets there, and stays; the label goes to the legend.
    ``hold_frames`` repeats the last frame, as a pause before the loop.
    ``legend_loc`` is the ``loc`` of matplotlib's legend.
    """
    if escape_radius is not None and not escape_radius > 0:
        raise ValueError("escape_radius must be positive")
    positions, _ = unpack_state(states)
    positions = as_float64(positions)
    rel_positions = positions - _reference_positions(positions, nodes, ref_idx)
    marks = [(range(len(positions))[index], rel_positions[index, body], label) for index, body, label in marks]
    if body_indices is not None:
        rel_positions = rel_positions[:, body_indices, :]
        nodes = [nodes[i] for i in body_indices]
    frame_indices = np.linspace(0, rel_positions.shape[0] - 1, frame_count, dtype=int)

    x = rel_positions[:, :, 0]
    y = rel_positions[:, :, 1]
    z = rel_positions[:, :, 2]
    coplanar = _is_coplanar(rel_positions)

    fig, ax = _hierarchy_axes(rel_positions, title, coplanar, min_extent=escape_radius or 0.0)
    if escape_radius is not None:
        _draw_escape_sphere(ax, escape_radius, coplanar)
    colors = plt.cm.tab10(np.linspace(0, 1, len(nodes)))
    markers = [
        ax.plot([], [], "o", color=colors[idx], ms=5)[0] for idx in range(len(nodes))
    ]

    if trail_frames is None:
        trails = [
            ax.plot([], [], lw=1.0, color=colors[idx], label=node.name)[0]
            for idx, node in enumerate(nodes)
        ]

        def set_trail(body_idx, pos, start_pos):
            frame_idx = frame_indices[pos]
            if coplanar:
                trails[body_idx].set_data(x[: frame_idx + 1, body_idx], y[: frame_idx + 1, body_idx])
            else:
                trails[body_idx].set_data(x[: frame_idx + 1, body_idx], y[: frame_idx + 1, body_idx])
                trails[body_idx].set_3d_properties(z[: frame_idx + 1, body_idx])
    else:
        # LineCollection/Line3DCollection give per-segment alpha (the
        # fade), but don't reliably carry a legend entry the way Line2D
        # does across matplotlib versions -- an invisible same-color
        # Line2D per body carries the label instead.
        for idx, node in enumerate(nodes):
            ax.plot([], [], lw=1.0, color=colors[idx], label=node.name)
        collection_cls = LineCollection if coplanar else Line3DCollection
        trails = [collection_cls([], lw=1.0, color=colors[idx]) for idx in range(len(nodes))]
        for trail in trails:
            # autolim=False: axis limits are already fixed by
            # _hierarchy_axes, and autolim would otherwise choke on an
            # empty collection before the first update() call fills it in.
            ax.add_collection(trail) if coplanar else ax.add_collection3d(trail, autolim=False)

        def set_trail(body_idx, pos, start_pos):
            # Dense range over every raw trajectory point between the two
            # animation frames (not just frame_indices[start_pos:pos+1] --
            # those are only ~frame_count points spread over the *entire*
            # run, often coarser than one orbital period, which would
            # connect near-random points on the fast inner orbit into a
            # star/zigzag instead of tracing it). Capped to
            # _MAX_TRAIL_POINTS so a very fine solve dt doesn't balloon the
            # segment count per frame -- that many points is already far
            # denser than needed for a smooth-looking curve.
            start_idx, end_idx = frame_indices[start_pos], frame_indices[pos]
            n_raw = end_idx - start_idx + 1
            if n_raw < 2:
                trails[body_idx].set_segments([])
                return
            sample_idx = np.linspace(start_idx, end_idx, min(n_raw, _MAX_TRAIL_POINTS), dtype=int)
            if coplanar:
                points = np.column_stack([x[sample_idx, body_idx], y[sample_idx, body_idx]])
            else:
                points = np.column_stack([x[sample_idx, body_idx], y[sample_idx, body_idx], z[sample_idx, body_idx]])
            segments = np.stack([points[:-1], points[1:]], axis=1)
            trails[body_idx].set_segments(segments)
            # Oldest segment ~transparent, most recent ~opaque -- the fade.
            trails[body_idx].set_alpha(np.linspace(0.05, 1.0, len(segments)))

    mark_points = [
        ax.plot([], [], ls="none", marker="XPD*"[idx % 4], ms=13 if idx % 4 == 3 else 9, color="gold",
                markeredgecolor="black", zorder=10, label=label)[0]
        for idx, (_, _, label) in enumerate(marks)
    ]

    ax.legend(loc=legend_loc, fontsize=8)

    def update(pos: int):
        frame_idx = frame_indices[pos]
        start_pos = 0 if trail_frames is None else max(0, pos - trail_frames)
        for body_idx in range(len(nodes)):
            set_trail(body_idx, pos, start_pos)
            if coplanar:
                markers[body_idx].set_data([x[frame_idx, body_idx]], [y[frame_idx, body_idx]])
            else:
                markers[body_idx].set_data([x[frame_idx, body_idx]], [y[frame_idx, body_idx]])
                markers[body_idx].set_3d_properties([z[frame_idx, body_idx]])
        for point, (state_idx, place, _) in zip(mark_points, marks):
            shown = place[:, None] if frame_idx >= state_idx else np.empty((3, 0))
            point.set_data(shown[0], shown[1])
            if not coplanar:
                point.set_3d_properties(shown[2])
        return [*trails, *markers, *mark_points]

    frames = [*range(len(frame_indices)), *[len(frame_indices) - 1] * hold_frames]
    animation = FuncAnimation(fig, update, frames=frames, blit=False)
    base_dir = Path(output_dir) if output_dir is not None else Path.cwd()
    suffix = "2d" if coplanar else "3d"
    output_path = base_dir / "figures" / f"{key}_{suffix}.gif"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return output_path


def plot_hierarchy(
    key: str,
    title: str,
    states: np.ndarray,
    nodes,
    output_dir: str | Path | None = None,
    *,
    animate: bool = False,
) -> list:
    """Save the trajectory plot (and, if requested, animation) of one solved hierarchy-template system.

    The plotting half of ``exotides.hierarchy.HierarchicalSystemTemplates.
    solve_hierarchy``'s solve half -- takes the ``(states, nodes)`` it
    returns directly, no re-solving involved. Always relative to ``nodes[0]``
    (``ref_idx=0``): every hierarchy template is validated to have the root
    star there (see ``HierarchicalSystemTemplates.validate``), which is what
    these plots have always shown the system relative to -- ``plot_orbit``/
    ``animate_orbit``'s own default (``ref_idx=None``, center of mass) is
    meant for non-hierarchical systems with no such natural root.

    Returns
    -------
    list of Path
        ``[plot_path]``, or ``[plot_path, animation_path]`` if ``animate``.
    """
    output_paths = [plot_orbit(key, title, states, nodes, output_dir, ref_idx=0)]
    if animate:
        output_paths.append(animate_orbit(key, title, states, nodes, output_dir, ref_idx=0))
    return output_paths


def plot_orbital_elements(
    key: str,
    title: str,
    t_hist,
    states: np.ndarray,
    p_init,
    body_idx: int,
    parent_idx,
    output_dir: str | Path | None = None,
    *,
    time_label: str = "time",
    angles: bool = False,
) -> Path | tuple[Path, Path]:
    """Save a 3-panel plot of one body's osculating (a, e, i) vs time.

    ``parent_idx`` is either a single body index (the simple two-body case,
    ``mu = G * (m_parent + m_body)``) or a sequence of indices -- for bodies
    whose true reference isn't just their immediate hierarchy parent (e.g. a
    P-type/circumbinary planet, whose orbit is around the *combined*
    binary barycenter, not one star alone; see the Jacobi-ordering note in
    README.md). In the sequence case, the reference position/velocity is
    the mass-weighted barycenter of those bodies (masses read from
    ``p_init``), and ``mu = G * (sum of those masses + m_body)`` -- so
    secular/periodic perturbation from the rest of the system shows up as
    real variation in the three panels, rather than as a spurious artifact
    of using the wrong reference mass/frame.

    If ``angles`` is True, also saves a second 3-panel plot of the
    osculating (lan, aop, ta) angles to ``{key}_angles.png``, and returns
    ``(elements_path, angles_path)`` instead of just ``elements_path``. Note
    ``lan``/``aop`` fall back to 0 wherever ``cartesian_to_keplerian`` finds
    the ascending node undefined (a coplanar instant, i.e. ``i`` exactly 0
    or 180 degrees) -- an artifact of that degeneracy, not a real jump.
    """
    positions, velocities = unpack_state(states)
    t = np.asarray(t_hist, dtype=np.float64)

    parent_indices = [parent_idx] if isinstance(parent_idx, int) else list(parent_idx)
    parent_masses = np.array([float(p_init[1 + idx]) for idx in parent_indices])
    total_parent_mass = float(parent_masses.sum())
    mu = float(p_init[0]) * (total_parent_mass + float(p_init[1 + body_idx]))

    n = len(t)
    a = np.empty(n)
    e = np.empty(n)
    inc = np.empty(n)
    lan = np.empty(n)
    aop = np.empty(n)
    ta = np.empty(n)
    for idx in range(n):
        ref_pos = np.average(positions[idx, parent_indices, :], axis=0, weights=parent_masses)
        ref_vel = np.average(velocities[idx, parent_indices, :], axis=0, weights=parent_masses)
        rel_pos = positions[idx, body_idx] - ref_pos
        rel_vel = velocities[idx, body_idx] - ref_vel
        elements = cartesian_to_keplerian(rel_pos, rel_vel, mu)
        a[idx] = elements["a"]
        e[idx] = elements["e"]
        inc[idx] = math.degrees(elements["i"])
        lan[idx] = math.degrees(elements["lan"])
        aop[idx] = math.degrees(elements["aop"])
        ta[idx] = math.degrees(elements["ta"])

    fig, (ax_a, ax_e, ax_i) = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

    ax_a.plot(t, a, color="tab:blue", lw=1.2)
    ax_a.set_ylabel("semi-major axis, a")
    ax_a.grid(True, alpha=0.3)

    ax_e.plot(t, e, color="tab:orange", lw=1.2)
    ax_e.set_ylabel("eccentricity, e")
    ax_e.grid(True, alpha=0.3)

    ax_i.plot(t, inc, color="tab:green", lw=1.2)
    ax_i.set_ylabel("inclination, i [deg]")
    ax_i.set_xlabel(time_label)
    ax_i.grid(True, alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()

    output_path = save_figure(fig, f"{key}_elements.png", output_dir=output_dir)
    plt.close(fig)

    if not angles:
        return output_path

    fig_ang, (ax_lan, ax_aop, ax_ta) = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

    ax_lan.plot(t, lan, color="tab:red", lw=1.2)
    ax_lan.set_ylabel("longitude of ascending node,\nlan [deg]")
    ax_lan.grid(True, alpha=0.3)

    ax_aop.plot(t, aop, color="tab:purple", lw=1.2)
    ax_aop.set_ylabel("argument of pericenter,\naop [deg]")
    ax_aop.grid(True, alpha=0.3)

    ax_ta.plot(t, ta, color="tab:brown", lw=1.2)
    ax_ta.set_ylabel("true anomaly, ta [deg]")
    ax_ta.set_xlabel(time_label)
    ax_ta.grid(True, alpha=0.3)

    fig_ang.suptitle(title)
    fig_ang.tight_layout()

    angles_path = save_figure(fig_ang, f"{key}_angles.png", output_dir=output_dir)
    plt.close(fig_ang)
    return output_path, angles_path


def pn_comparison_diagnostics(
    key: str,
    masses,
    elements,
    tend,
    dt,
    speed_of_light: float,
    *,
    body_idx: int = 1,
    parent_idx=0,
    G: float = 1.0,
    names=None,
    solver_settings: dict | None = None,
) -> dict:
    """
    Newtonian-vs-1PN integration and pericenter-drift diagnostics for one
    hierarchy-template configuration -- the numerical half of
    ``plot_pn_comparison``, split out so a caller that only needs the
    ``diagnostics`` dict (e.g. a fast pytest check with no figure to save)
    can skip matplotlib entirely. See ``plot_pn_comparison`` for the meaning
    of every parameter.

    Returns
    -------
    dict with keys ``t_n``, ``rel_n``, ``angles_n``, ``t_p``, ``rel_p``,
    ``angles_p`` (the raw data ``plot_pn_comparison`` plots) and
    ``diagnostics`` (``{"newtonian_drift_deg": float, "pn_drift_deg": float}``).
    """
    from .hierarchy import HierarchicalSystemTemplates

    solver_settings = dict(solver_settings or {})

    t_n, states_n, p_n, _ = HierarchicalSystemTemplates.solve_nbody(
        key, masses, elements=elements, G=G, names=names, tend=tend, dt=dt,
        physics="newtonian", **solver_settings,
    )
    t_p, states_p, _, _ = HierarchicalSystemTemplates.solve_nbody(
        key, masses, elements=elements, G=G, names=names, tend=tend, dt=dt,
        physics="pn", speed_of_light=speed_of_light, **solver_settings,
    )

    positions_n, velocities_n = unpack_state(states_n)
    positions_p, velocities_p = unpack_state(states_p)
    # See as_float64: np.linalg.norm/np.sqrt below can't run on dtype=object
    # gmpy2.mpfr arrays (is_mpfr=True in solver_settings), and this plot is
    # display-only anyway -- no precision loss that matters.
    positions_n = as_float64(positions_n)
    velocities_n = as_float64(velocities_n)
    positions_p = as_float64(positions_p)
    velocities_p = as_float64(velocities_p)

    parent_indices = [parent_idx] if isinstance(parent_idx, int) else list(parent_idx)
    parent_masses = np.array([float(p_n[1 + idx]) for idx in parent_indices])
    mu = G * (float(parent_masses.sum()) + float(p_n[1 + body_idx]))

    def _reference(positions, velocities, idx):
        ref_pos = np.average(positions[idx, parent_indices, :], axis=0, weights=parent_masses)
        ref_vel = np.average(velocities[idx, parent_indices, :], axis=0, weights=parent_masses)
        return ref_pos, ref_vel

    rel_n = positions_n[:, body_idx] - np.array(
        [_reference(positions_n, velocities_n, idx)[0] for idx in range(len(positions_n))]
    )
    rel_p = positions_p[:, body_idx] - np.array(
        [_reference(positions_p, velocities_p, idx)[0] for idx in range(len(positions_p))]
    )

    def _pericenter_angles_deg(positions, velocities):
        angle = np.empty(len(positions))
        for idx in range(len(positions)):
            ref_pos, ref_vel = _reference(positions, velocities, idx)
            r_vec = positions[idx, body_idx] - ref_pos
            v_vec = velocities[idx, body_idx] - ref_vel
            r = np.linalg.norm(r_vec)
            h_vec = np.cross(r_vec, v_vec)
            e_vec = np.cross(v_vec, h_vec) / mu - r_vec / r
            angle[idx] = math.atan2(e_vec[1], e_vec[0])
        return np.degrees(np.unwrap(angle))

    angles_n = _pericenter_angles_deg(positions_n, velocities_n)
    angles_p = _pericenter_angles_deg(positions_p, velocities_p)

    return {
        "t_n": t_n, "rel_n": rel_n, "angles_n": angles_n,
        "t_p": t_p, "rel_p": rel_p, "angles_p": angles_p,
        "diagnostics": {
            "newtonian_drift_deg": float(abs(angles_n[-1] - angles_n[0])),
            "pn_drift_deg": float(abs(angles_p[-1] - angles_p[0])),
        },
    }


def plot_pn_comparison(
    key: str,
    masses,
    elements,
    tend,
    dt,
    speed_of_light: float,
    output_dir: str | Path | None = None,
    *,
    body_idx: int = 1,
    parent_idx=0,
    G: float = 1.0,
    names=None,
    solver_settings: dict | None = None,
) -> tuple[Path, dict]:
    """
    Integrate one hierarchy-template configuration twice -- plain Newtonian
    gravity and with the 1PN pairwise correction (``physics="newtonian"``
    vs. ``physics="pn"``, see ``exotides/hierarchy.py`` and
    ``exotides/relativity.py``) -- and plot both the relative-orbit
    trajectory and the pericenter-longitude drift of ``body_idx`` relative
    to ``parent_idx``, side by side. Works with *any* catalog template, not
    just a bare two-body one -- point ``body_idx``/``parent_idx`` at
    whichever pair you want to examine (e.g. a planet and its host star, or
    one component of a stellar binary/triple).

    ``parent_idx`` is either a single body index or a sequence of indices --
    for bodies whose true reference isn't just one other body (e.g. the
    outer star of a nested triple, whose orbit is around the *combined*
    inner pair, not one component alone; see the Jacobi-ordering note in
    README.md and ``plot_orbital_elements``, which uses the same
    convention). The reference position/velocity is the mass-weighted
    barycenter of those bodies, and ``mu = G * (sum of those masses +
    m_body)`` -- correct even when ``body_idx`` and ``parent_idx`` are
    comparable-mass bodies (e.g. two stars in a binary), unlike a naive
    ``mu = G * m_parent`` that silently assumes ``body_idx`` is negligible.

    The Newtonian orbit stays a fixed, closed ellipse; the PN orbit visibly
    precesses. Delegates the actual integration/diagnostics to
    ``pn_comparison_diagnostics``.

    Returns
    -------
    output_path : Path
    diagnostics : dict
        ``{"newtonian_drift_deg": float, "pn_drift_deg": float}`` -- total
        pericenter-longitude drift (degrees) accumulated over ``tend`` for
        each physics choice, e.g. to sanity-check that the Newtonian run
        stayed flat while the PN run precessed measurably more.
    """
    result = pn_comparison_diagnostics(
        key, masses, elements, tend, dt, speed_of_light,
        body_idx=body_idx, parent_idx=parent_idx, G=G, names=names,
        solver_settings=solver_settings,
    )
    t_n, rel_n, angles_n = result["t_n"], result["rel_n"], result["angles_n"]
    t_p, rel_p, angles_p = result["t_p"], result["rel_p"], result["angles_p"]

    fig, (ax_orbit, ax_angle) = plt.subplots(1, 2, figsize=(11, 5))

    ax_orbit.plot(rel_n[:, 0], rel_n[:, 1], color="tab:blue", lw=1.2, label="Newtonian")
    ax_orbit.plot(rel_p[:, 0], rel_p[:, 1], color="tab:red", lw=1.0, alpha=0.8, label="1PN")
    ax_orbit.set_xlabel("x")
    ax_orbit.set_ylabel("y")
    ax_orbit.axis("equal")
    ax_orbit.set_title(f"{key}: relative orbit")
    ax_orbit.legend(loc="upper right", fontsize=8)
    ax_orbit.grid(True, alpha=0.3)

    ax_angle.plot(t_n, angles_n, color="tab:blue", lw=1.2, label="Newtonian")
    ax_angle.plot(t_p, angles_p, color="tab:red", lw=1.2, label="1PN")
    ax_angle.set_xlabel("time")
    ax_angle.set_ylabel("pericenter longitude [deg]")
    ax_angle.set_title("Apsidal precession")
    ax_angle.legend(loc="upper left", fontsize=8)
    ax_angle.grid(True, alpha=0.3)

    fig.suptitle(f"Newtonian vs. 1PN dynamics -- {key} (c={speed_of_light:g})")
    fig.tight_layout()

    output_path = save_figure(fig, f"{key}_newtonian_vs_pn.png", output_dir=output_dir)
    plt.close(fig)

    return output_path, result["diagnostics"]


# ---------------------------------------------------------------------------
# Chaos, long-term evolution and accuracy
# ---------------------------------------------------------------------------

# Categorical colours, told apart with colour-blind vision in this order, and
# the single-hue ramp of the maps (light: regular, dark: chaotic).
_SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
_MAP_RAMP = ("#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
_REFERENCE = dict(color="#666666", lw=1.0, ls="--", zorder=1)
_NO_VALUE = "#c4c4c4"


def _colored_runs(runs):
    """``(label, run, color)`` of each entry of the dict ``runs``."""
    if not 1 <= len(runs) <= len(_SERIES_COLORS):
        raise ValueError(f"from 1 to {len(_SERIES_COLORS)} runs can be told apart in one figure, got {len(runs)}")
    return [(label, run, color) for (label, run), color in zip(runs.items(), _SERIES_COLORS)]


def _positive(values):
    """``values`` with ``nan`` where a logarithmic axis cannot show them."""
    values = as_float64(np.asarray(values))
    with np.errstate(invalid="ignore"):
        return np.where(values > 0.0, values, np.nan)


def _save_and_close(fig, title, filename, output_dir):
    fig.suptitle(title)
    fig.tight_layout()
    output_path = save_figure(fig, filename, output_dir=output_dir)
    plt.close(fig)
    return output_path


def plot_chaos_indicators(
    key: str,
    title: str,
    results,
    output_dir: str | Path | None = None,
    *,
    time_label: str = "elapsed time",
) -> Path:
    """Save the mean MEGNO and the largest Lyapunov exponent vs elapsed time.

    ``results`` is one ``VariationalResult`` (``VariationalSystem.integrate``)
    or a dict ``{label: result}`` to compare several. On a regular orbit the
    mean MEGNO tends to 2 (dashed line) and the finite-time exponent keeps
    decreasing, roughly like ln(t)/t; on a chaotic one the first grows with
    time and the second levels off. Instants at which the exponent is not
    positive are left out of its logarithmic axis.

    Saved as ``{key}_chaos.png``.
    """
    runs = results if isinstance(results, dict) else {"": results}
    fig, (ax_megno, ax_mlce) = plt.subplots(2, 1, figsize=(8, 7))
    for label, result, color in _colored_runs(runs):
        # Without the first point, where neither is defined.
        elapsed = np.abs(as_float64(result.t - result.t0))[1:]
        ax_megno.plot(elapsed, as_float64(result.mean_megno)[1:], color=color, lw=1.6, label=label)
        ax_mlce.loglog(elapsed, _positive(result.mlce[1:]), color=color, lw=1.6, label=label)
    ax_megno.axhline(2.0, **_REFERENCE)
    ax_megno.annotate("2: regular", (1.0, 2.0), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                      textcoords="offset points", ha="right", fontsize=8, color="#666666")
    ax_megno.set_ylabel("mean MEGNO")
    ax_mlce.set_ylabel("largest Lyapunov exponent\n(finite time)")
    for ax in (ax_megno, ax_mlce):
        ax.set_xlabel(time_label)
        ax.grid(True, alpha=0.3)
    if len(runs) > 1:
        ax_megno.legend(loc="upper left", fontsize=8)
    return _save_and_close(fig, title, f"{key}_chaos.png", output_dir)


def _cell_edges(centres, scale):
    """Edges of the cells centred on ``centres``, halfway between them on an axis of that ``scale``."""
    centres = np.asarray(centres, dtype=np.float64)
    if centres.ndim != 1 or len(centres) < 2 or not (np.diff(centres) > 0.0).all():
        raise ValueError("the axes of a map need at least two values, in increasing order")
    if scale == "log":
        return np.exp(_cell_edges(np.log(centres), "linear"))
    middle = 0.5 * (centres[1:] + centres[:-1])
    return np.concatenate([[2 * centres[0] - middle[0]], middle, [2 * centres[-1] - middle[-1]]])


def plot_stability_map(
    key: str,
    title: str,
    x,
    y,
    values,
    output_dir: str | Path | None = None,
    *,
    x_label: str = "x",
    y_label: str = "y",
    value_label: str = "mean MEGNO",
    limits: tuple[float, float] = (2.0, 4.0),
    xscale: str = "linear",
    yscale: str = "linear",
) -> Path:
    """Save a map of a chaos indicator over a grid of two parameters.

    ``values`` holds one value per pair, as a list with ``x`` varying
    fastest or as an array of shape ``(len(y), len(x))``. The output of
    ``megno_ensemble`` is used as it is, exceptions of failed cases
    (``on_error="return"``) included::

        cases = [{"elements": elements(a, e)} for e in es for a in as_]
        megno = megno_ensemble(cases, on_error="return", ...)
        plot_stability_map("map", "Stability", as_, es, megno)

    Cases without a finite value, such as those stopped by a collision, are
    drawn in grey. ``limits`` are the
    values at the two ends of the colour scale, beyond which it saturates:
    the default suits the mean MEGNO, 2 on regular orbits. ``xscale`` and
    ``yscale`` are ``"linear"`` or ``"log"``.

    Saved as ``{key}_map.png``.
    """
    flat = values.ravel() if isinstance(values, np.ndarray) else [
        v for row in values for v in (row if isinstance(row, (list, tuple, np.ndarray)) else [row])]
    if len(flat) != len(x) * len(y):
        raise ValueError(f"a map of {len(x)} x {len(y)} cells needs {len(x) * len(y)} values, got {len(flat)}")
    numbers = np.array([np.nan if isinstance(v, Exception) else float(v) for v in flat])
    failed = any(isinstance(v, Exception) for v in flat)
    grid = np.ma.masked_invalid(numbers.reshape(len(y), len(x)))

    ramp = LinearSegmentedColormap.from_list("exotides_map", _MAP_RAMP).with_extremes(bad=_NO_VALUE)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    mesh = ax.pcolormesh(_cell_edges(x, xscale), _cell_edges(y, yscale), grid, cmap=ramp,
                         vmin=limits[0], vmax=limits[1])
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    below, above = bool((grid < limits[0]).any()), bool((grid > limits[1]).any())
    extend = {(False, False): "neither", (True, False): "min", (False, True): "max", (True, True): "both"}
    fig.colorbar(mesh, ax=ax, label=value_label, extend=extend[below, above])
    if np.ma.is_masked(grid):
        ax.legend(handles=[Patch(color=_NO_VALUE, label="integration stopped by an error" if failed else "no value")], loc="upper left",
                  bbox_to_anchor=(0.0, -0.1), frameon=False, fontsize=8)
    return _save_and_close(fig, title, f"{key}_map.png", output_dir)


def plot_secular_evolution(
    key: str,
    title: str,
    runs: dict,
    output_dir: str | Path | None = None,
    *,
    inner: int = 0,
    outer: int = 1,
    time_label: str = "time",
) -> Path:
    """Save the eccentricity of an orbit and its inclination to another one vs time.

    ``runs`` is a dict ``{label: (t, y)}`` with the states ``y`` of
    ``SecularHierarchy`` or ``SecularTriple`` (not ``SinglyAveragedTriple``,
    whose outer orbit is a position and a velocity). The osculating orbits
    of an N-body run have that form too, which compares both::

        t, y = model.integrate(y0, p, 0.0, tend, dt)
        y_nbody, _ = model.osculating(states, masses)
        plot_secular_evolution("zlk", "ZLK cycles", {"N-body": (t_nbody, y_nbody), "averaged": (t, y)})

    Later runs are drawn on top of earlier ones. ``inner`` and ``outer`` are
    indices into the orbits of the model.

    Saved as ``{key}_secular.png``.
    """
    from .analysis.secular import SecularHierarchy

    fig, (ax_e, ax_i) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    for label, (t, y), color in _colored_runs(runs):
        t, y = as_float64(np.asarray(t)), as_float64(np.asarray(y))
        ax_e.plot(t, np.linalg.norm(y[:, 6 * inner + 3:6 * inner + 6], axis=1), color=color, lw=1.6, label=label)
        ax_i.plot(t, np.degrees(SecularHierarchy.mutual_inclination(y, inner, outer)), color=color, lw=1.6)
    ax_e.set_ylabel("eccentricity")
    ax_i.set_ylabel("mutual inclination [deg]")
    ax_i.set_xlabel(time_label)
    for ax in (ax_e, ax_i):
        ax.grid(True, alpha=0.3)
    if len(runs) > 1:
        ax_e.legend(loc="best", fontsize=8)
    return _save_and_close(fig, title, f"{key}_secular.png", output_dir)


def _relative_change(values):
    """``|values / values[0] - 1|`` in float64, computed at the precision of ``values``."""
    values = np.asarray(values)
    with state_context(values):
        return np.array([float(abs(value / values[0] - 1)) for value in values])


def plot_energy_error(
    key: str,
    title: str,
    runs: dict,
    output_dir: str | Path | None = None,
    *,
    time_label: str = "time",
    quantity: str = "energy",
) -> Path:
    """Save the relative error |E(t)/E(0) - 1| of several runs vs time.

    ``runs`` is a dict ``{label: (t, E)}``, with ``E`` the energy at each
    time from ``compute_energy`` or, without the cancellation that hides the
    accuracy of a tight orbit, ``JacobiTransform.energy``; or any other
    constant of the motion, named in ``quantity``. ``gmpy2.mpfr`` energies
    (``precision="dd"`` or ``"mpfr"``) are compared at their own precision.
    Exact zeros, the first point among them, are not drawn.

    Saved as ``{key}_energy_error.png``.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, (t, energy), color in _colored_runs(runs):
        ax.semilogy(as_float64(np.asarray(t)), _positive(_relative_change(energy)), color=color, lw=1.6,
                    marker="o", ms=3, label=label)
    ax.set_xlabel(time_label)
    ax.set_ylabel(f"relative {quantity} error")
    ax.grid(True, alpha=0.3)
    if len(runs) > 1:
        ax.legend(loc="best", fontsize=8)
    return _save_and_close(fig, title, f"{key}_energy_error.png", output_dir)


def plot_close_approach(
    key: str,
    title: str,
    t_hist,
    states: np.ndarray,
    integrator,
    output_dir: str | Path | None = None,
    *,
    pair: tuple[int, int] | None = None,
    time_label: str = "time",
) -> Path:
    """Save 1 - e of a binary vs time, with the intervals in which it was regularised.

    ``t_hist`` and ``states`` are the output of ``integrator.integrate``, a
    ``CloseApproachIntegrator`` whose last run must be that one (the shaded
    intervals are read from its ``switches``). ``pair`` is the binary, two
    bodies joined directly by an orbit; by default the first one that was
    regularised, or the first one of the tree if none was. The dashed line is
    the eccentricity at which regularisation starts.

    Saved as ``{key}_close_approach.png``.
    """
    pairs = {frozenset(bodies): k for k, *bodies in integrator.candidates}
    if pair is None:
        pair = integrator.switches[0]["pair"] if integrator.switches else integrator.candidates[0][1:]
    if frozenset(pair) not in pairs:
        raise ValueError(f"pair must be one of {[c[1:] for c in integrator.candidates]}, got {pair}")
    k = pairs[frozenset(pair)]

    t = as_float64(np.asarray(t_hist))
    w = as_float64(integrator.transform.to_jacobi(states))
    r, v = w[:, 6 * k:6 * k + 3], w[:, 6 * k + 3:6 * k + 6]
    mu = float(integrator.G * sum(integrator.transform.masses[b] for b in pair))
    # 1 - e^2 from the angular momentum and the energy, then 1 - e: the
    # difference 1 - |e| would have no digits left near a collision.
    inverse_a = 2.0 / np.linalg.norm(r, axis=1) - np.sum(v * v, axis=1) / mu
    one_minus_e2 = np.sum(np.cross(r, v) ** 2, axis=1) / mu * inverse_a
    one_minus_e = one_minus_e2 / (1.0 + np.sqrt(np.maximum(1.0 - one_minus_e2, 0.0)))

    fig, ax = plt.subplots(figsize=(8, 5))
    ends = [switch["time"] for switch in integrator.switches[1:]] + [t[-1]]
    label = "regularised"
    for switch, end in zip(integrator.switches, ends):
        if switch["to"] != "jacobi" and frozenset(switch["pair"]) == frozenset(pair):
            ax.axvspan(switch["time"], end, color="#e6e6e6", lw=0, label=label)
            label = None
    ax.semilogy(t, _positive(one_minus_e), color=_SERIES_COLORS[0], lw=1.6)
    ax.axhline(1.0 - integrator.e_enter, label=f"e = {integrator.e_enter:g}", **_REFERENCE)
    ax.set_xlabel(time_label)
    ax.set_ylabel("1 - e")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    return _save_and_close(fig, title, f"{key}_close_approach.png", output_dir)
