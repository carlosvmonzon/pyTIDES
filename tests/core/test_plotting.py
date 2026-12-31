"""
tests/core/test_plotting.py

The figures of exotides.plotting that show results of the analysis and
close-approach modules: what is drawn is the data it should be (read back
from the figure), and the file is saved under its name.

Run as a script, it draws one real example of each in figures/.
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

# tests/ on sys.path for the shared helpers package, also when this file runs as a script.
_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from exotides import plotting  # noqa: E402
from exotides.analysis.ensemble import megno_ensemble  # noqa: E402
from exotides.analysis.secular import SecularHierarchy, SecularTriple  # noqa: E402
from exotides.analysis.variational import VariationalResult, VariationalSystem  # noqa: E402
from exotides.core import HAS_GMPY2, TidesSolver, gmpy2  # noqa: E402
from exotides.integrators.close_approach import CloseApproachIntegrator  # noqa: E402
from exotides.jacobi import JacobiTransform, make_jacobi_mincseries  # noqa: E402
from exotides.nbody import nbody_mincseries  # noqa: E402
from helpers import PYTHON_DIR, triple_state  # noqa: E402


@pytest.fixture
def figures(monkeypatch):
    """The figures saved during the test, in order."""
    saved = []
    original = plotting.save_figure

    def save(fig, *args, **kwargs):
        saved.append(fig)
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(plotting, "save_figure", save)
    return saved


@pytest.mark.parametrize("z", [0.0, 0.5])
def test_animation_escape_sphere(tmp_path, monkeypatch, z):
    """A fixed circle (2D) or sphere (3D) of the given radius, inside the axes."""
    figs = []
    monkeypatch.setattr(plotting.plt, "close", figs.append)
    states = np.zeros((4, 12))
    states[:, 0], states[:, 2] = [1.0, 0.5, -0.5, -1.0], z
    nodes = [SimpleNamespace(name=name, mass=1.0) for name in "ab"]
    path = plotting.animate_orbit("case", "t", states, nodes, tmp_path, frame_count=2, escape_radius=3.0)
    assert path.exists() and path.name == ("case_3d.gif" if z else "case_2d.gif")
    ax = figs[0].axes[0]
    line, = [line for line in ax.lines if line.get_label() == "escape radius = 3"]
    data = line.get_data_3d() if z else line.get_data()
    assert np.allclose(np.sqrt(sum(np.asarray(c) ** 2 for c in data)), 3.0)
    assert ax.get_xlim()[1] > 3.0 and ax.get_ylim()[0] < -3.0
    with pytest.raises(ValueError, match="positive"):
        plotting.animate_orbit("case", "t", states, nodes, tmp_path, escape_radius=0.0)


@pytest.mark.parametrize("z", [0.0, 0.5])
def test_animation_marks(tmp_path, monkeypatch, z):
    """A mark is at the place of its body, from its state on; the last frame is held."""
    figs, seen = [], []
    monkeypatch.setattr(plotting.plt, "close", figs.append)

    class Recorder(plotting.FuncAnimation):
        def __init__(self, fig, update, frames, **kwargs):
            def record(pos):
                artists = update(pos)
                seen.append((pos, len(np.atleast_1d(artists[-1].get_data()[0]))))
                return artists
            super().__init__(fig, record, frames=frames, **kwargs)

    monkeypatch.setattr(plotting, "FuncAnimation", Recorder)
    states = np.zeros((4, 12))
    states[:, 0], states[:, 2] = [1.0, 0.5, -0.5, -1.0], z
    nodes = [SimpleNamespace(name=name, mass=1.0) for name in "ab"]
    plotting.animate_orbit("case", "t", states, nodes, tmp_path, frame_count=4, ref_idx=1, body_indices=[0],
                           marks=[(2, 0, "here")], hold_frames=2)
    assert seen[-6:] == [(0, 0), (1, 0), (2, 1), (3, 1), (3, 1), (3, 1)]
    mark, = [line for line in figs[0].axes[0].lines if line.get_label() == "here"]
    place = mark.get_data_3d() if z else mark.get_data()
    assert np.allclose(np.ravel(place), [-0.5, 0.0, z][:len(place)])


def variational_result(rate, t0=0.0, direction=1.0, number=float):
    """A result whose tangent vector grows like exp(rate |t - t0|)."""
    t = np.array([number(t0 + direction * k) for k in range(6)])
    log_norms = np.array([[number(rate) * k] for k in range(6)])
    megno = np.array([number("nan")] + [number(2 + k) for k in range(1, 6)])
    empty = np.zeros((6, 1))
    return VariationalResult(t=t, states=empty, tangents=empty, log_norms=log_norms, megno=megno,
                             mean_megno=megno, t0=number(t0))


def test_chaos_indicators(tmp_path, figures):
    results = {"growing": variational_result(0.3), "shrinking": variational_result(-0.3),
               "backwards": variational_result(0.3, t0=10.0, direction=-1.0)}
    path = plotting.plot_chaos_indicators("orbit", "title", results, tmp_path)
    assert path == tmp_path / "figures" / "orbit_chaos.png" and path.stat().st_size > 0
    ax_megno, ax_mlce = figures[0].axes
    for line in ax_megno.lines[:3]:
        assert np.array_equal(line.get_xdata(), [1, 2, 3, 4, 5])
        assert np.array_equal(line.get_ydata(), [3, 4, 5, 6, 7])
    growing, shrinking, backwards = (line.get_ydata() for line in ax_mlce.lines)
    assert np.allclose(growing, 0.3) and np.allclose(backwards, 0.3)
    assert np.isnan(shrinking).all()
    assert [text.get_text() for text in ax_megno.get_legend().get_texts()] == list(results)

    plotting.plot_chaos_indicators("one", "title", results["growing"], tmp_path)
    assert figures[1].axes[0].get_legend() is None
    if HAS_GMPY2:
        plotting.plot_chaos_indicators("mpfr", "title", variational_result("0.3", number=gmpy2.mpfr), tmp_path)
        assert np.allclose(figures[2].axes[1].lines[0].get_ydata(), 0.3)
    for wrong in ({}, {str(k): results["growing"] for k in range(9)}):
        with pytest.raises(ValueError, match="1 to 8"):
            plotting.plot_chaos_indicators("orbit", "title", wrong, tmp_path)


def test_stability_map(tmp_path, figures):
    x, y = [1.0, 10.0, 100.0], [0.1, 0.3]
    values = [2.0, 3.0, 9.0, ValueError("failed"), float("nan"), 2.5]
    path = plotting.plot_stability_map("grid", "title", x, y, values, tmp_path, xscale="log")
    assert path == tmp_path / "figures" / "grid_map.png" and path.stat().st_size > 0
    ax = figures[0].axes[0]
    mesh = ax.collections[0]
    drawn = mesh.get_array().reshape(2, 3)
    assert np.array_equal(drawn.mask, [[False, False, False], [True, True, False]])
    assert np.array_equal(drawn[0], [2.0, 3.0, 9.0]) and drawn[1, 2] == 2.5
    edges = mesh.get_coordinates()
    assert np.allclose(edges[0, :, 0], 10.0 ** np.array([-0.5, 0.5, 1.5, 2.5]))
    assert np.allclose(edges[:, 0, 1], [0.0, 0.2, 0.4])
    assert "stopped by an error" in ax.get_legend().get_texts()[0].get_text()

    # The same as an array and as a list of rows.
    grid = np.arange(6.0).reshape(2, 3)
    for same in (grid, grid.tolist(), list(grid)):
        plotting.plot_stability_map("array", "title", x, y, same, tmp_path)
        assert np.array_equal(figures[-1].axes[0].collections[0].get_array().ravel(), np.arange(6.0))
        assert figures[-1].axes[0].get_legend() is None

    with pytest.raises(ValueError, match="needs 6 values"):
        plotting.plot_stability_map("bad", "title", x, y, values[:5], tmp_path)
    with pytest.raises(ValueError, match="increasing"):
        plotting.plot_stability_map("bad", "title", x[::-1], y, values, tmp_path)


def test_secular_evolution(tmp_path, figures):
    masses = [1.0, 0.01, 0.5]
    model = SecularTriple()
    p = model.params(masses, 1.0, 30.0)
    y0 = model.state((0.1, math.radians(60.0), 0.3, 0.0), (0.2, 0.0, 0.0, 0.0))
    y = np.array([y0, model.state((0.4, math.radians(50.0), 0.3, 1.0), (0.2, 0.0, 0.0, 0.0))])
    assert len(p) == model.npar
    path = plotting.plot_secular_evolution("triple", "title", {"a": ([0.0, 1.0], y), "b": ([0.0, 2.0], y)}, tmp_path)
    assert path == tmp_path / "figures" / "triple_secular.png" and path.stat().st_size > 0
    ax_e, ax_i = figures[0].axes
    assert np.allclose(ax_e.lines[0].get_ydata(), [0.1, 0.4])
    assert np.allclose(ax_i.lines[1].get_ydata(), [60.0, 50.0])
    assert np.array_equal(ax_i.lines[1].get_xdata(), [0.0, 2.0])
    plotting.plot_secular_evolution("outer", "title", {"a": ([0.0, 1.0], y)}, tmp_path, inner=1, outer=0)
    assert np.allclose(figures[1].axes[0].lines[0].get_ydata(), 0.2)


def test_energy_error(tmp_path, figures):
    t = [0.0, 1.0, 2.0]
    runs = {"double": (t, np.array([-2.0, -2.0 * (1 + 1e-10), -2.0]))}
    if HAS_GMPY2:
        with gmpy2.context(gmpy2.get_context(), precision=120):
            e0 = gmpy2.mpfr("-0.1")
            runs["mpfr"] = (t, np.array([e0, e0 * (1 + gmpy2.mpfr("1e-30")), e0], dtype=object))
    path = plotting.plot_energy_error("run", "title", runs, tmp_path)
    assert path == tmp_path / "figures" / "run_energy_error.png" and path.stat().st_size > 0
    lines = figures[0].axes[0].lines
    assert np.isnan(lines[0].get_ydata()[[0, 2]]).all() and abs(lines[0].get_ydata()[1] / 1e-10 - 1) < 1e-5
    if HAS_GMPY2:
        # Seen only at the precision of the energies.
        assert abs(lines[1].get_ydata()[1] / 1e-30 - 1) < 1e-5


def test_close_approach(tmp_path, figures):
    masses = [1.0, 0.5, 1.0]
    integrator = CloseApproachIntegrator(JacobiTransform.from_tree(masses, ((0, 1), 2)), e_enter=0.9, e_leave=0.85,
                                         tolrel=1e-13, tolabs=1e-13)
    # A ZLK cycle, through a high eccentricity; and an orbit that stays in Jacobi mode.
    tk = SecularTriple.zlk_timescale(SecularTriple.params(masses, 1.0, 10.0))
    y0 = triple_state(masses, (1.0, 0.1, math.radians(89.5), 0.0, 0.0, 0.0), (10.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    t, states = integrator.integrate(y0, 0.0, 2 * tk, tk / 100)
    switches = integrator.switches
    assert switches
    path = plotting.plot_close_approach("zlk", "title", t, states, integrator, tmp_path)
    assert path == tmp_path / "figures" / "zlk_close_approach.png" and path.stat().st_size > 0
    ax = figures[0].axes[0]
    drawn = ax.lines[0].get_ydata()
    assert abs(drawn[0] - 0.9) < 1e-12
    starts = [s["time"] for s in switches if s["to"] == "ks"]
    spans = [(patch.get_x(), patch.get_x() + patch.get_width()) for patch in ax.patches]
    assert np.allclose([a for a, _ in spans], starts)
    inside = np.zeros(len(t), dtype=bool)
    for a, b in spans:
        inside |= (t >= a) & (t <= b)
    # Regularised exactly where the eccentricity asks for it.
    assert inside[drawn < 0.0999].all() and not inside[drawn > 0.1501].any()

    with pytest.raises(ValueError, match="pair must be one of"):
        plotting.plot_close_approach("zlk", "title", t, states, integrator, tmp_path, pair=(0, 2))
    t, states = integrator.integrate(y0, 0.0, 1.0, 0.1)
    plotting.plot_close_approach("quiet", "title", t, states, integrator, tmp_path)
    assert not figures[1].axes[0].patches


# ---------------------------------------------------------------------------
# Examples for figures/ (python tests/core/test_plotting.py)
# ---------------------------------------------------------------------------

def draw_chaos_indicators(output_dir):
    """A regular and a chaotic orbit of Henon-Heiles."""
    def rhs(t, y, p):
        return [y[2], y[3], -y[0] - 2 * y[0] * y[1], -y[1] - y[0] * y[0] + y[1] * y[1]]

    def start(y, energy):
        return [0.0, y, math.sqrt(2 * energy - y * y + 2 * y ** 3 / 3), 0.0]

    system = VariationalSystem(rhs, 4)
    runs = {"regular, E = 1/12": start(0.1, 1 / 12), "chaotic, E = 1/6": start(-0.1, 1 / 6 - 1e-4)}
    return plotting.plot_chaos_indicators(
        "henon_heiles", "Hénon-Heiles: a regular and a chaotic orbit",
        {label: system.integrate(y0, [], 0.0, 2000.0, 1.0) for label, y0 in runs.items()}, output_dir)


def draw_stability_map(output_dir):
    """Two Jupiter-mass planets, by the orbit of the outer one."""
    masses = [1.0, 1e-3, 1e-3]
    zero = dict(a=1.0, e=0.0, i=0.0, lan=0.0, aop=0.0, ta=0.0)
    axes, eccentricities = np.linspace(1.15, 1.75, 40), np.linspace(0.0, 0.3, 20)
    cases = [{"elements": {0: None, 1: zero, 2: {**zero, "a": a, "e": e, "ta": 2.0}}}
             for e in eccentricities for a in axes]
    megno = megno_ensemble(cases, chunksize=4, on_error="return", key="star_two_planets", masses=masses,
                           tend=200 * math.pi, dt=0.5 * math.pi, tolrel=1e-10, tolabs=1e-10)
    return plotting.plot_stability_map(
        "two_planets", "Two Jupiters: MEGNO after 100 inner orbits", axes, eccentricities, megno, output_dir,
        x_label="semi-major axis of the outer planet [inner one = 1]", y_label="eccentricity of the outer planet")


def draw_secular_evolution(output_dir):
    """A ZLK cycle of a planet under a distant star, averaged and direct."""
    masses = [1.0, 1e-3, 0.5]
    y0 = triple_state(masses, (1.0, 0.05, math.radians(65.0), 0.0, 0.5, 0.0), (15.0, 0.2, 0.0, 0.0, 0.0, 1.0))
    model, y, p = SecularHierarchy.from_state(y0, masses, ((0, 1), 2))
    tend = 5 * model.zlk_timescale(p)
    averaged = model.integrate(y, p, 0.0, tend, tend / 500)
    tr = JacobiTransform.from_tree(masses, ((0, 1), 2))
    solver = TidesSolver(make_jacobi_mincseries(tr), 18, 4, tolrel=1e-12, tolabs=1e-12, error_groups=tr.error_groups())
    t, states = solver.solve(tr.to_jacobi(y0), [1.0, *masses], 0.0, tend, tend / 1500)
    direct = model.osculating(tr.to_barycentric(states), masses)[0]
    return plotting.plot_secular_evolution(
        "zlk_planet", "Von Zeipel-Lidov-Kozai cycle of a planet", {"N-body": (t, direct), "averaged": averaged},
        output_dir)


def draw_energy_error(output_dir):
    """A binary about 800 times faster than the outer orbit of its triple."""
    masses = [1.0, 0.5, 0.8]
    y0 = triple_state(masses, (0.01, 0.3, 0.0, 0.0, 0.0, 0.0), (1.0, 0.2, 0.6, 0.3, 0.5, 1.0))
    tr = JacobiTransform.from_tree(masses, ((0, 1), 2))
    p, span = [1.0, *masses], (0.0, 1.0, 0.02)
    t, states = TidesSolver(nbody_mincseries, 18, 4, tolrel=1e-15, tolabs=1e-15).solve(y0, p, *span)
    runs = {"barycentric, float64": (t, tr.energy(tr.to_jacobi(states), 1.0))}
    settings = {"Jacobi, float64": dict(tolrel=1e-15, tolabs=1e-15)}
    if HAS_GMPY2:
        settings["Jacobi, double-double"] = dict(tolrel=1e-28, tolabs=1e-28, maxord=60, precision="dd")
    for label, options in settings.items():
        solver = TidesSolver(make_jacobi_mincseries(tr), 18, 4, error_groups=tr.error_groups(), **options)
        t, states = solver.solve(tr.to_jacobi(y0), p, *span)
        runs[label] = (t, tr.energy(states, 1.0))
    return plotting.plot_energy_error("tight_triple", "Tight binary inside a triple", runs, output_dir)


def draw_close_approach(output_dir):
    """The binary of a triple, taken to e = 0.997 by a ZLK cycle."""
    masses = [1.0, 0.5, 1.0]
    integrator = CloseApproachIntegrator(JacobiTransform.from_tree(masses, ((0, 1), 2)), tolrel=1e-14, tolabs=1e-14)
    y0 = triple_state(masses, (1.0, 0.1, math.radians(89.5), 0.0, 0.0, 0.0), (10.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    tend = 3 * SecularTriple.zlk_timescale(SecularTriple.params(masses, 1.0, 10.0))
    t, states = integrator.integrate(y0, 0.0, tend, tend / 2000)
    return plotting.plot_close_approach("zlk_binary", "Binary of a triple through a ZLK cycle", t, states, integrator,
                                        output_dir)


def main():
    for draw in (draw_chaos_indicators, draw_secular_evolution, draw_energy_error, draw_close_approach,
                 draw_stability_map):
        print(f"figure saved to: {draw(PYTHON_DIR)}")


if __name__ == "__main__":
    main()
