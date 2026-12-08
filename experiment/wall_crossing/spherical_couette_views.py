"""
spherical_couette_views.py - local pictures of the wall shells and the fluid particles of the spherical Couette case
at R1 / h = 10 (dx = 0.0125): cross-sections through each shell and face-on views of the first layers.

    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_views

Reads (logs/spherical_couette/, this machine): the walls a run dumped (pole_walls.npz), the fluid as loaded
(r10_re1_initial_state.npz: scratch dump of load_case_v7's result), a run's slab samples (slabs.npz), polar caps
(poles.npz) and a trace's neighbourhood (trace_event<k>.npz). Writes PNG files to
claude/thesis_data/ch5_spherical_couette/fast/figures/.

Coordinates of a panel: n = the distance to the sphere of the mesh's vertex radius, positive into the fluid, in dx;
s, t = arc lengths along the sphere from the panel's centre, in dx. A particle is drawn as a circle of diameter
0.5 dx (a cross-section shows the particles of a slice one dx thick).
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing.spherical_couette import DATA, INNER, OUT_ROOT, OUTER          # noqa: E402

FIGURES = DATA / "fast" / "figures"
SPACING = 0.0125
SUPPORT = 0.05
MESH_FACTOR = 1.0000450820447566          # the icosphere's vertex radius over the exact radius (equal volume)
# colours: the fluid one blue; the wall layers one hue from dark (layer 0, next to the fluid) to light (layer 3);
# the flagged particle a reserved red with its own marker and a label
FLUID = "#2a78d6"
WALL_LAYERS = ("#5b3a1a", "#93602c", "#c79556", "#e6cba3")
FLAG = "#d1343f"
INK, MUTED, GRID = "#1f2328", "#59636e", "#d9dee3"


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6, "figure.dpi": 200,
                         "savefig.dpi": 200, "axes.titlesize": 9.5, "axes.titleweight": "regular"})
    return plt


def load_walls(run: str) -> dict:
    with np.load(OUT_ROOT / run / "pole_walls.npz") as archive:
        return {"positions": archive["positions"].astype(np.float64), "bodies": archive["body_ids"].astype(np.int64),
                "layers": (archive["plane_ids"] & np.uint32(0xF)).astype(np.int64),
                "volumes": archive["volumes"].astype(np.float64)}


def frame(theta_degrees: float, phi_degrees: float) -> tuple:
    """(e_r, e_theta, e_phi) at a direction."""
    theta, phi = math.radians(theta_degrees), math.radians(phi_degrees)
    e_r = np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])
    e_theta = np.array([math.cos(theta) * math.cos(phi), math.cos(theta) * math.sin(phi), -math.sin(theta)])
    e_phi = np.array([-math.sin(phi), math.cos(phi), 0.0])
    return e_r, e_theta, e_phi


def local(positions: np.ndarray, sphere: str, theta_degrees: float, phi_degrees: float) -> tuple:
    """(s, t, n) in dx of positions about the point (theta, phi) of a sphere: s along e_theta, t along e_phi (arc
    lengths on the sphere: the angle between the directions times R), n = distance to the sphere into the fluid."""
    radius_sphere = (INNER if sphere == "inner" else OUTER) * MESH_FACTOR
    e_r, e_theta, e_phi = frame(theta_degrees, phi_degrees)
    radius = np.linalg.norm(positions, axis=1)
    unit = positions / radius[:, None]
    along = np.clip(unit @ e_r, -1.0, 1.0)
    angle = np.arccos(along)
    tangent = unit - along[:, None] * e_r
    length = np.maximum(np.linalg.norm(tangent, axis=1), 1e-300)
    s = radius_sphere * angle * (tangent @ e_theta) / length
    t = radius_sphere * angle * (tangent @ e_phi) / length
    n = (radius - radius_sphere) * (1.0 if sphere == "inner" else -1.0)
    return s / SPACING, t / SPACING, n / SPACING


def circles(axis, x, y, colour, radius=0.25, alpha=1.0, edge="none", zorder=2, linewidth=0.0):
    from matplotlib.collections import EllipseCollection
    if len(x) == 0:
        return
    collection = EllipseCollection(np.full(len(x), 2 * radius), np.full(len(x), 2 * radius), np.zeros(len(x)),
                                   offsets=np.column_stack([x, y]), units="xy", transOffset=axis.transData,
                                   facecolors=colour, edgecolors=edge, linewidths=linewidth, alpha=alpha, zorder=zorder)
    axis.add_collection(collection)


def tidy(axis, xlabel: str, ylabel: str):
    axis.set_aspect("equal")
    axis.grid(True, color=GRID, linewidth=0.4, zorder=0)
    axis.set_axisbelow(True)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def cross_sections(plt, walls: dict, fluid: np.ndarray, label: str, name: str) -> pathlib.Path:
    """Two rows (outer shell, inner shell) x three places (theta = 90, 45, 3 degrees at phi = 0): the slice |t| < dx/2."""
    figure, axes = plt.subplots(2, 3, figsize=(12.0, 7.6), constrained_layout=True)
    for row, sphere in enumerate(("outer", "inner")):
        body = 0 if sphere == "outer" else 1
        wall_rows = walls["bodies"] == body
        for column, theta in enumerate((90.0, 45.0, 3.0)):
            axis = axes[row, column]
            s, t, n = local(walls["positions"][wall_rows], sphere, theta, 0.0)
            layers = walls["layers"][wall_rows]
            keep = (np.abs(t) < 0.5) & (np.abs(s) < 9.0)
            for layer, colour in enumerate(WALL_LAYERS):
                chosen = keep & (layers == layer)
                circles(axis, s[chosen], n[chosen], colour)
            s, t, n = local(fluid, sphere, theta, 0.0)
            keep = (np.abs(t) < 0.5) & (np.abs(s) < 9.0) & (n < 8.0) & (n > -1.0)
            circles(axis, s[keep], n[keep], FLUID)
            axis.axhline(0.0, color=INK, linewidth=0.8, zorder=1)
            axis.set_xlim(-8.0, 8.0)
            axis.set_ylim(-4.3, 6.3)
            axis.set_yticks(np.arange(-4, 7, 1))
            tidy(axis, "沿球面的弧长 s / Δx（θ 方向）", "到球面的距离 n / Δx（流体一侧为正）")
            axis.set_title(("外球壳（$R_2$，静止）" if sphere == "outer" else "内球壳（$R_1$，转动）")
                           + f"，θ = {theta:g}°，φ = 0")
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=6, color=FLUID, label="流体粒子")]
    handles += [plt.Line2D([], [], marker="o", linestyle="", markersize=6, color=colour, label=f"壁面粒子，第 {layer} 层")
                for layer, colour in enumerate(WALL_LAYERS)]
    handles.append(plt.Line2D([], [], color=INK, linewidth=0.8, label="网格球面"))
    figure.legend(handles=handles, loc="outside lower center", ncol=6, frameon=False)
    figure.suptitle(f"同心球 $R_1/h$ = 10（Δx = 0.0125 m）：壳层与流体的截面，取厚 1Δx 的薄片；{label}", fontsize=11)
    path = FIGURES / name
    figure.savefig(path)
    plt.close(figure)
    return path


def support_map(walls: dict, sphere: str, theta: float, phi: float, half: float, cells: int = 81) -> tuple:
    """The walls' support (percent of the sphere's median) at 0.35 dx above the sphere on a (s, t) grid."""
    from scipy.spatial import cKDTree
    from experiment.wall_crossing.spherical_couette_pole import wall_support
    body = 0 if sphere == "outer" else 1
    rows = walls["bodies"] == body
    positions, volumes = walls["positions"][rows], walls["volumes"][rows]
    tree = cKDTree(positions)
    radius_sphere = (INNER if sphere == "inner" else OUTER) * MESH_FACTOR
    sign = 1.0 if sphere == "inner" else -1.0
    e_r, e_theta, e_phi = frame(theta, phi)
    axis_values = np.linspace(-half, half, cells)
    grid_s, grid_t = np.meshgrid(axis_values, axis_values, indexing="ij")
    offset = (grid_s[..., None] * e_theta + grid_t[..., None] * e_phi) * SPACING
    angle = np.linalg.norm(offset, axis=-1) / radius_sphere
    direction = offset / np.maximum(np.linalg.norm(offset, axis=-1), 1e-300)[..., None]
    unit = np.cos(angle)[..., None] * e_r + np.sin(angle)[..., None] * direction
    points = unit.reshape(-1, 3) * (radius_sphere + sign * 0.35 * SPACING)
    values = wall_support(tree, positions, volumes, points, SUPPORT)
    # the sphere's median from a coarse set of points
    count = 20000
    index = np.arange(count) + 0.5
    z = 1.0 - 2.0 * index / count
    azimuth = math.pi * (1.0 + math.sqrt(5.0)) * index
    everywhere = np.column_stack([np.sqrt(1 - z * z) * np.cos(azimuth), np.sqrt(1 - z * z) * np.sin(azimuth), z])
    median = float(np.median(wall_support(tree, positions, volumes, everywhere * (radius_sphere + sign * 0.35 * SPACING),
                                          SUPPORT)))
    return axis_values, 100.0 * (values.reshape(cells, cells) / median - 1.0)


def face_on(plt, axis, walls: dict, fluid: np.ndarray, sphere: str, theta: float, phi: float, half: float, title: str,
            flagged: np.ndarray | None = None, strip: float | None = None):
    """Looking along the normal: wall layer 0 (open circles of diameter dx) and the fluid's first layer (n < 0.75 dx)
    coloured by its distance to the sphere."""
    import matplotlib
    body = 0 if sphere == "outer" else 1
    rows = (walls["bodies"] == body) & (walls["layers"] == 0)
    s, t, n = local(walls["positions"][rows], sphere, theta, phi)
    keep = (np.abs(s) < half + 1) & (np.abs(t) < half + 1)
    circles(axis, t[keep], s[keep], "none", radius=0.5, edge=WALL_LAYERS[1], linewidth=0.7, zorder=2)
    s, t, n = local(fluid, sphere, theta, phi)
    keep = (np.abs(s) < half + 1) & (np.abs(t) < half + 1) & (n < 0.75)
    norm = matplotlib.colors.Normalize(0.30, 0.60)
    colours = matplotlib.cm.Blues_r(0.15 + 0.75 * norm(n[keep]))
    circles(axis, t[keep], s[keep], colours, radius=0.27, zorder=3)
    if flagged is not None:
        fs, ft, fn = local(np.atleast_2d(flagged), sphere, theta, phi)
        axis.plot(ft, fs, marker="s", markersize=13, markerfacecolor="none", markeredgecolor=FLAG, markeredgewidth=1.4,
                  linestyle="", zorder=5)
        axis.annotate("快粒子", (ft[0], fs[0]), xytext=(ft[0] + 1.6, fs[0] + 2.2), color=INK, fontsize=9,
                      bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": FLAG, "linewidth": 0.8},
                      arrowprops={"arrowstyle": "-", "color": FLAG, "linewidth": 0.8}, zorder=6)
    axis.set_xlim(-(strip if strip else half), strip if strip else half)
    axis.set_ylim(-half, half)
    tidy(axis, "t / Δx（φ 方向）", "s / Δx（θ 方向）")
    axis.set_title(title)
    return matplotlib.cm.ScalarMappable(norm=norm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "first_layer", matplotlib.cm.Blues_r(np.linspace(0.15, 0.90, 64))))


def support_panel(plt, axis, walls: dict, sphere: str, theta: float, phi: float, half: float, title: str,
                  flagged: np.ndarray | None = None):
    import matplotlib
    axis_values, percent = support_map(walls, sphere, theta, phi, half)
    # diverging: two hues with a neutral grey midpoint
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("support", ["#b2182b", "#e9a28f", "#e3e3e3", "#93b7dd",
                                                                           "#2166ac"])
    image = axis.pcolormesh(axis_values, axis_values, percent, cmap=cmap, vmin=-6.0, vmax=6.0, shading="nearest",
                            zorder=1, rasterized=True)
    body = 0 if sphere == "outer" else 1
    rows = (walls["bodies"] == body) & (walls["layers"] == 0)
    s, t, n = local(walls["positions"][rows], sphere, theta, phi)
    keep = (np.abs(s) < half) & (np.abs(t) < half)
    axis.plot(t[keep], s[keep], marker="o", markersize=1.6, linestyle="", color=INK, alpha=0.55, zorder=3)
    if flagged is not None:
        fs, ft, fn = local(np.atleast_2d(flagged), sphere, theta, phi)
        axis.plot(ft, fs, marker="s", markersize=13, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.2,
                  linestyle="", zorder=5)
    axis.set_xlim(-half, half)
    axis.set_ylim(-half, half)
    tidy(axis, "t / Δx（φ 方向）", "s / Δx（θ 方向）")
    axis.grid(False)
    axis.set_title(title)
    return image


def slice_explained(plt, walls: dict, uniform_walls: dict | None) -> pathlib.Path:
    """Why a cross-section of a wall layer shows gaps and pairs: wall layer 0 of the outer shell at the equator, face
    on (the slice |t| < dx/2 shaded, its particles filled) above the same slice seen from the side; and the in-layer
    nearest-neighbour distances of every wall particle (both ways of making the walls)."""
    from scipy.spatial import cKDTree
    figure = plt.figure(figsize=(12.5, 6.6), constrained_layout=True)
    grid = figure.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.0, 0.62])
    top, bottom, histogram = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[1, 0]), figure.add_subplot(grid[:, 1])
    rows = (walls["bodies"] == 0) & (walls["layers"] == 0)
    s, t, n = local(walls["positions"][rows], "outer", 90.0, 0.0)
    near = (np.abs(s) < 9.5) & (np.abs(t) < 4.5)
    inside = near & (np.abs(t) < 0.5)
    top.axhspan(-0.5, 0.5, color=GRID, alpha=0.9, zorder=1, linewidth=0)
    circles(top, s[near & ~inside], t[near & ~inside], "none", radius=0.5, edge=WALL_LAYERS[1], linewidth=0.7, zorder=2)
    circles(top, s[inside], t[inside], WALL_LAYERS[0], radius=0.5, alpha=0.9, zorder=3)
    top.set_xlim(-8.0, 8.0)
    top.set_ylim(-3.6, 3.6)
    tidy(top, "s / Δx（θ 方向）", "t / Δx（φ 方向，垂直于截面）")
    top.set_title("正视：外球壳壁面第 0 层（圆的直径 = Δx）；灰带 = 截面图取的薄片 |t| < Δx/2，实心 = 落在薄片里的粒子")
    for layer, colour in enumerate(WALL_LAYERS):
        layer_rows = (walls["bodies"] == 0) & (walls["layers"] == layer)
        ls, lt, ln = local(walls["positions"][layer_rows], "outer", 90.0, 0.0)
        chosen = (np.abs(ls) < 9.5) & (np.abs(lt) < 0.5)
        circles(bottom, ls[chosen], ln[chosen], colour, radius=0.5 if layer == 0 else 0.25, alpha=0.9 if layer == 0 else 1.0)
    bottom.axhline(0.0, color=INK, linewidth=0.8, zorder=1)
    bottom.set_xlim(-8.0, 8.0)
    bottom.set_ylim(-4.3, 0.6)
    tidy(bottom, "s / Δx（θ 方向）", "n / Δx")
    bottom.set_title("侧视：同一个薄片。第 0 层就是上图的实心粒子（同样画成直径 Δx），看上去有疏有密")
    bins = np.linspace(0.80, 1.20, 41)
    for label, source, colour in (("泊松撒点 + 逐层松弛（现在的做法）", walls, WALL_LAYERS[1]),
                                  ("Fibonacci 布点（运行 C）", uniform_walls, FLUID)):
        if source is None:
            continue
        distances = []
        for body in (0, 1):
            for layer in range(4):
                points = source["positions"][(source["bodies"] == body) & (source["layers"] == layer)]
                distances.append(cKDTree(points).query(points, k=2)[0][:, 1] / SPACING)
        distances = np.concatenate(distances)
        histogram.hist(distances, bins=bins, histtype="stepfilled", alpha=0.45, color=colour, density=True, label=label)
        histogram.hist(distances, bins=bins, histtype="step", color=colour, density=True, linewidth=1.2)
    histogram.axvline(math.sqrt(2.0 / math.sqrt(3.0)), color=MUTED, linewidth=0.8, linestyle="--")
    histogram.annotate("六角点阵\n1.075", (math.sqrt(2.0 / math.sqrt(3.0)), 0.62), xycoords=("data", "axes fraction"),
                       xytext=(5, 0), textcoords="offset points", ha="left", va="top", color=MUTED, fontsize=8.5)
    histogram.set_xlabel("同一层内最近邻的距离 / Δx")
    histogram.set_ylabel("概率密度")
    histogram.set_title("两个球、四层的全部壁面粒子")
    histogram.grid(True, color=GRID, linewidth=0.4)
    histogram.set_axisbelow(True)
    for side in ("top", "right"):
        histogram.spines[side].set_visible(False)
    histogram.legend(frameon=False, loc="upper left")
    figure.suptitle("截面图里壁面的“空洞”和“挤在一起”：薄片切过无序排列的投影效果", fontsize=11)
    path = FIGURES / "shell_slice_explained.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="r10_re1_d1001", help="the run of the walls, slabs, caps and trace (run A)")
    parser.add_argument("--uniform-run", default="r10_re1_d1001_walls", help="the run with the walls made again (run C)")
    parser.add_argument("--initial", default="r10_re1_initial_state.npz")
    arguments = parser.parse_args()
    plt = setup()
    FIGURES.mkdir(parents=True, exist_ok=True)
    walls = load_walls(arguments.run)
    written = []
    # 1. cross-sections: the fluid as loaded, and a running sample
    initial_path = OUT_ROOT / arguments.initial
    if initial_path.exists():
        with np.load(initial_path) as archive:
            initial = archive["fluid"].astype(np.float64)
        written.append(cross_sections(plt, walls, initial, "加载后的初始状态（t = 0）", "shell_sections_initial.png"))
    with np.load(OUT_ROOT / arguments.run / "slabs.npz") as archive:
        last = len(archive["times"]) - 1
        slab = archive[f"positions_{last:03d}"].astype(np.float64)
        slab_time = float(archive["times"][last])
    written.append(cross_sections(plt, walls, slab, f"运行 A（默认设置），t = {slab_time:.1f} s", "shell_sections_running.png"))
    # 2. face on, the outer shell: its weakest spot (the third trace of run A) and an ordinary strip of the slab
    with np.load(OUT_ROOT / arguments.run / "trace_event02.npz") as archive:
        target = int(archive["targets"][0])
        ball = archive["position_voxel_id_000"][:, :3].astype(np.float64)
        step = int(archive["steps"][0])
    centre = ball[target]
    theta = math.degrees(math.acos(centre[2] / np.linalg.norm(centre)))
    phi = math.degrees(math.atan2(centre[1], centre[0]))
    figure, axes = plt.subplots(1, 3, figsize=(13.0, 5.2), constrained_layout=True,
                                gridspec_kw={"width_ratios": [1.0, 0.62, 1.0]})
    mappable = face_on(plt, axes[0], walls, ball, "outer", theta, phi, 6.0,
                       f"外球壳最弱的一点（θ {theta:.1f}°，φ {phi:.1f}°），运行 A 第 {step} 步", flagged=centre)
    face_on(plt, axes[1], walls, slab, "outer", 60.0, 0.0, 6.0, f"普通位置（θ 60°，φ 0），t = {slab_time:.1f} s", strip=3.6)
    image = support_panel(plt, axes[2], walls, "outer", theta, phi, 6.0, "最弱点处的壁面支撑（离壁 0.35Δx 处）", flagged=centre)
    figure.colorbar(mappable, ax=[axes[0], axes[1]], location="bottom", shrink=0.5, pad=0.02,
                    label="流体第一层到球面的距离 n / Δx（深 = 近）")
    figure.colorbar(image, ax=axes[2], location="bottom", shrink=0.8, pad=0.02, label="壁面支撑相对球面中位数的偏差 (%)")
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor="none",
                          markeredgecolor=WALL_LAYERS[1], label="壁面第 0 层（圆的直径 = Δx）"),
               plt.Line2D([], [], marker="o", linestyle="", markersize=5, color=FLUID, label="流体第一层（n < 0.75Δx）"),
               plt.Line2D([], [], marker="s", linestyle="", markersize=9, markerfacecolor="none", markeredgecolor=FLAG,
                          label="被追踪的快粒子")]
    figure.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    path = FIGURES / "shell_face_outer.png"
    figure.savefig(path)
    plt.close(figure)
    written.append(path)
    # 3. face on, the inner shell's north pole: as loaded, running, and the walls made again
    with np.load(OUT_ROOT / arguments.run / "poles.npz") as archive:
        cap_initial = archive["positions_000"].astype(np.float64)
        last = len(archive["times"]) - 1
        cap_running = archive[f"positions_{last:03d}"].astype(np.float64)
        cap_time = float(archive["times"][last])
    panels = [(walls, cap_initial, "泊松撒点的壁面，流体初始状态（t = 0）"),
              (walls, cap_running, f"泊松撒点的壁面，运行 A，t = {cap_time:.1f} s")]
    uniform = OUT_ROOT / arguments.uniform_run
    if (uniform / "poles.npz").exists():
        with np.load(uniform / "poles.npz") as archive:
            last = len(archive["times"]) - 1
            panels.append((load_walls(arguments.uniform_run), archive[f"positions_{last:03d}"].astype(np.float64),
                           f"Fibonacci 布点的壁面，运行 C，t = {float(archive['times'][last]):.1f} s"))
    figure, axes = plt.subplots(1, len(panels) + 1, figsize=(4.4 * (len(panels) + 1), 5.0), constrained_layout=True)
    for axis, (panel_walls, cap, title) in zip(axes, panels):
        mappable = face_on(plt, axis, panel_walls, cap[cap[:, 2] > 0], "inner", 0.0, 0.0, 6.0, title)
        axis.set_xlabel("y / Δx")
        axis.set_ylabel("x / Δx")
    image = support_panel(plt, axes[-1], walls, "inner", 0.0, 0.0, 6.0, "泊松壁面的支撑（离壁 0.35Δx 处）")
    axes[-1].set_xlabel("y / Δx")
    axes[-1].set_ylabel("x / Δx")
    figure.colorbar(mappable, ax=list(axes[:-1]), location="bottom", shrink=0.4, pad=0.02,
                    label="流体第一层到球面的距离 n / Δx（深 = 近）")
    figure.colorbar(image, ax=axes[-1], location="bottom", shrink=0.8, pad=0.02, label="壁面支撑相对球面中位数的偏差 (%)")
    figure.suptitle("内球壳北极（沿 −z 方向看，中心是极点）：壁面第 0 层（空心圆，直径 Δx）与流体第一层（n < 0.75Δx）", fontsize=11)
    path = FIGURES / "shell_face_inner_pole.png"
    figure.savefig(path)
    plt.close(figure)
    written.append(path)
    uniform_walls = load_walls(arguments.uniform_run) if (uniform / "pole_walls.npz").exists() else None
    written.append(slice_explained(plt, walls, uniform_walls))
    for path in written:
        print(f"[views] {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
