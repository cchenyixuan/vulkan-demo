"""dam_surface_compare.py - the free surface of the 3-D dam break in the tank of DualSPHysics' CaseDambreak (not the
SPHERIC test 2 tank, as this file said earlier) from particle positions, with one definition for this solver and for
DualSPHysics, and the figure that lays the profiles over each other.

    reduce-ours           --series DIR --case CASE.yaml --out FILE.npz
    reduce-dualsphysics   --data-dir DIR --spacing DP --partvtk PartVTK.exe --out FILE.npz
    figure                --runs LABEL=FILE.npz [LABEL=FILE.npz ...] --times T [T ...] --out PREFIX
    table                 --runs LABEL=FILE.npz ... --reference LABEL=FILE.npz ... --times T [T ...]

The definition (the same for every code). Coordinates start at the inner faces of the tank. In a vertical plane
y = const the fluid particles within 4 spacings of the plane are counted in cells of 2 x 2 spacings in (x, z). A
cell is wet when it holds at least half the particles of the rest lattice. The free surface over a column x is the
top of the longest unbroken run of wet cells of that column: spray and thin tongues above a gap are left out, and
so is a gap at the floor (a boundary model may keep the fluid a few spacings off the wall), by the same rule for
every code. Two planes: the side plane halfway between a side wall and the obstacle (the flow there passes the
obstacle), and the centre plane (through the obstacle). The front is the far end, in the side plane, of the water
body that starts at the back wall: the last wet column before the first gap of more than one dry column."""
import argparse
import json
import pathlib
import subprocess
import tempfile

import numpy as np

CELL_IN_SPACINGS = 2.0
SLAB_HALF_WIDTH_IN_SPACINGS = 4.0
WET_FRACTION = 0.5
TANK_LENGTH = 1.6           # m, the nominal inner length; cells beyond the last lattice column stay dry
TANK_WIDTH = 0.67
PROFILE_HEIGHT = 0.72
OBSTACLE_Y = (0.24, 0.36)
PLANES = {"side": 0.5 * OBSTACLE_Y[0], "centre": 0.5 * TANK_WIDTH}


def surface_profile(fluid: np.ndarray, spacing: float, plane_y: float) -> tuple:
    """(x of the column centres, surface height, wet-cell map) in the plane y = plane_y."""
    cell = CELL_IN_SPACINGS * spacing
    half_width = SLAB_HALF_WIDTH_IN_SPACINGS * spacing
    columns = int(np.ceil(TANK_LENGTH / cell))
    rows = int(np.ceil(PROFILE_HEIGHT / cell))
    chosen = fluid[np.abs(fluid[:, 1] - plane_y) < half_width]
    column = np.floor(chosen[:, 0] / cell).astype(np.int64)
    row = np.floor(chosen[:, 2] / cell).astype(np.int64)
    inside = (column >= 0) & (column < columns) & (row >= 0) & (row < rows)
    count = np.bincount(column[inside] * rows + row[inside], minlength=columns * rows).reshape(columns, rows)
    expected = cell * cell * 2.0 * half_width / spacing ** 3
    wet = count >= WET_FRACTION * expected
    # the longest unbroken run of wet cells of every column: its top
    height = np.zeros(columns)
    for column_index in range(columns):
        padded = np.concatenate(([False], wet[column_index], [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        if edges.size == 0:
            continue
        starts, ends = edges[0::2], edges[1::2]
        longest = int(np.argmax(ends - starts))
        height[column_index] = ends[longest] * cell
    return (np.arange(columns) + 0.5) * cell, height, wet


def front_position(x: np.ndarray, height: np.ndarray, spacing: float) -> float:
    """The far end of the water body that starts at the back wall: the last wet column before the first gap of
    more than one dry column (drops ahead of the front are left out)."""
    wet = height > 0.0
    last = -1
    for column_index in range(wet.shape[0]):
        if wet[column_index]:
            last = column_index
        elif column_index - last > 1:
            break
    return float(x[last] + 0.5 * CELL_IN_SPACINGS * spacing) if last >= 0 else 0.0


def reduce_frames(frames, spacing: float) -> dict:
    """frames: iterable of (time, fluid positions in tank coordinates)."""
    result = {"spacing": np.float64(spacing), "time": [], "fluid_particles": [], "front": []}
    for name in PLANES:
        result[f"surface_{name}"] = []
    for time_value, fluid in frames:
        result["time"].append(time_value)
        result["fluid_particles"].append(fluid.shape[0])
        for name, plane_y in PLANES.items():
            x, height, wet = surface_profile(fluid, spacing, plane_y)
            result[f"surface_{name}"].append(height)
            if name == "side":
                result["front"].append(front_position(x, height, spacing))
        result["x"] = x
        print(f"  t = {time_value:.4f} s: {fluid.shape[0]} fluid particles, front {result['front'][-1]:.3f} m",
              flush=True)
    return {key: np.asarray(value) for key, value in result.items()}


def reduce_ours(arguments) -> int:
    import yaml
    case_path = pathlib.Path(arguments.case)
    physics = yaml.safe_load(case_path.read_text(encoding="utf-8"))["physics"]
    spacing = 2.0 * float(physics["particle_radius"])
    time_step = float(physics["cfl"]) * float(physics["h"]) / float(physics["speed_of_sound"])
    wall = np.load(case_path.parent / "wall.npy", mmap_mode="r")[:, 0:3]
    # 4 wall layers: the inner face is half a spacing inside the innermost layer
    origin = np.asarray(wall.min(axis=0), dtype=np.float64) + 3.5 * spacing

    def frames():
        initial = np.asarray(np.load(case_path.parent / "fluid.npy", mmap_mode="r")[:, 0:3], dtype=np.float64)
        yield 0.0, initial - origin
        for path in sorted(pathlib.Path(arguments.series).glob("step_*.npz")):
            with np.load(path) as stored:
                position = stored["position"].astype(np.float64)
                material = stored["material"]
            yield int(path.stem.split("_")[1]) * time_step, position[material == 0] - origin

    np.savez_compressed(arguments.out, **reduce_frames(frames(), spacing))
    return 0


def reduce_dualsphysics(arguments) -> int:
    data_directory = pathlib.Path(arguments.data_dir)
    parts = sorted(int(path.stem.split("_")[1]) for path in data_directory.glob("Part_????.bi4"))

    def frames():
        for part in parts:
            with tempfile.TemporaryDirectory(prefix="dam_part_") as scratch:
                prefix = pathlib.Path(scratch) / "fluid"
                completed = subprocess.run([arguments.partvtk, "-dirdata", str(data_directory), "-savecsv",
                                            str(prefix), "-onlytype:-all,+fluid", "-vars:-all,+rhop",
                                            f"-first:{part}", f"-last:{part}"], capture_output=True, text=True)
                csv_path = pathlib.Path(scratch) / f"fluid_{part:04d}.csv"
                if completed.returncode != 0 or not csv_path.exists():
                    raise RuntimeError(f"PartVTK failed for part {part}: {completed.stdout[-300:]}")
                with open(csv_path, encoding="utf-8", errors="replace") as handle:
                    handle.readline()
                    time_value = float(handle.readline().split(";")[0])
                rows = np.loadtxt(csv_path, delimiter=";", skiprows=4, usecols=(0, 1, 2))
            # the boundary particles sit on the planes 0 and the tank's size: the wall face is taken half a
            # spacing inside them, as for our walls
            yield time_value, rows - 0.5 * arguments.spacing

    np.savez_compressed(arguments.out, **reduce_frames(frames(), arguments.spacing))
    return 0


def figure(arguments) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8b5fbf", "#5b6770", "#c2405a"]
    styles = ["-", "--", "-", "-.", ":", "--", "-"]
    runs = []
    for item in arguments.runs:
        label, path = item.split("=", 1)
        with np.load(path) as stored:
            runs.append((label, {key: stored[key] for key in stored.files}))
    record = {"definition": __doc__.split("The definition")[1].strip(), "times": {}, "front": {}}
    for plane in PLANES:
        figure_object, axes = plt.subplots(len(arguments.times), 1, figsize=(7.2, 1.75 * len(arguments.times) + 0.9),
                                           sharex=True, squeeze=False)
        for axis, wanted in zip(axes[:, 0], arguments.times):
            notes = []
            for index, (label, data) in enumerate(runs):
                frame = int(np.argmin(np.abs(data["time"] - wanted)))
                notes.append(f"{label}: {float(data['time'][frame]):.4f} s")
                axis.step(data["x"], data[f"surface_{plane}"][frame], where="mid", color=colours[index % len(colours)],
                          linestyle=styles[index % len(styles)], linewidth=1.3, label=label)
                record["times"].setdefault(f"{wanted:g}", {})[label] = float(data["time"][frame])
            if plane == "centre":
                axis.axvspan(0.9, 1.02, color="#cfcfc9", zorder=0)
            axis.set_ylabel("$z_s$ (m)")
            axis.set_ylim(0.0, 0.36)
            axis.set_xlim(0.0, TANK_LENGTH)
            axis.text(0.985, 0.9, f"$t$ = {wanted:.3f} s", transform=axis.transAxes, ha="right", va="top")
            axis.grid(axis="y", color="#e4e4e0", linewidth=0.6)
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
        axes[-1, 0].set_xlabel("$x$ (m)")
        axes[0, 0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8.5)
        figure_object.tight_layout()
        for extension in ("png", "pdf"):
            figure_object.savefig(f"{arguments.out}_surface_{plane}.{extension}", dpi=200)
        plt.close(figure_object)
    figure_object, axis = plt.subplots(figsize=(5.2, 3.6))
    for index, (label, data) in enumerate(runs):
        axis.plot(data["time"], data["front"], color=colours[index % len(colours)], linestyle=styles[index % len(styles)],
                  marker="o", markersize=3.0, linewidth=1.3, label=label)
        record["front"][label] = {"time": [float(value) for value in data["time"]],
                                  "front": [float(value) for value in data["front"]],
                                  "fluid_particles": [int(value) for value in data["fluid_particles"]]}
    axis.set_xlabel("$t$ (s)")
    axis.set_ylabel("front position, side plane (m)")
    axis.grid(color="#e4e4e0", linewidth=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.legend(frameon=False, fontsize=8)
    figure_object.tight_layout()
    for extension in ("png", "pdf"):
        figure_object.savefig(f"{arguments.out}_front.{extension}", dpi=200)
    plt.close(figure_object)
    pathlib.Path(f"{arguments.out}_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"[dam] figures {arguments.out}_surface_{{side,centre}}, {arguments.out}_front", flush=True)
    return 0


def table(arguments) -> int:
    """Front, area under the surface line and rms distance of the surface height from the reference (the mean of
    the --reference runs, over the columns that are wet in every run compared and lie before --x-limit: the
    obstacle's splash is left out), per plane and time. Markdown."""
    def load(item):
        label, path = item.split("=", 1)
        with np.load(path) as stored:
            return label, {key: stored[key] for key in stored.files}

    runs = [load(item) for item in arguments.runs]
    references = [load(item) for item in arguments.reference]
    for plane in PLANES:
        print(f"\n{plane} plane, x < {arguments.x_limit:g} m for the rms; cells of "
              f"{1000 * CELL_IN_SPACINGS * float(references[0][1]['spacing']):.2f} mm\n")
        print("| run | " + " | ".join(f"t = {wanted:.3f} s" for wanted in arguments.times) + " |")
        print("|---|" + "---|" * len(arguments.times))
        for label, data in runs + references:
            cells = []
            for wanted in arguments.times:
                frame = int(np.argmin(np.abs(data["time"] - wanted)))
                height = data[f"surface_{plane}"][frame]
                target = np.zeros_like(height)
                common = (height > 0.0) & (data["x"] < arguments.x_limit)
                for _, other in references:
                    other_frame = int(np.argmin(np.abs(other["time"] - wanted)))
                    target += other[f"surface_{plane}"][other_frame] / len(references)
                    common &= other[f"surface_{plane}"][other_frame] > 0.0
                rms = 1000.0 * float(np.sqrt(np.mean((height[common] - target[common]) ** 2)))
                mean = 1000.0 * float(np.mean(height[common] - target[common]))
                area = float(height.sum() * (data["x"][1] - data["x"][0]))
                cells.append(f"front {float(data['front'][frame]):.3f} m, area {area:.4f} m², "
                             f"rms {rms:.1f} mm, mean {mean:+.1f} mm")
            print(f"| {label} | " + " | ".join(cells) + " |")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    ours = commands.add_parser("reduce-ours")
    ours.add_argument("--series", required=True)
    ours.add_argument("--case", required=True)
    ours.add_argument("--out", required=True)
    other = commands.add_parser("reduce-dualsphysics")
    other.add_argument("--data-dir", required=True)
    other.add_argument("--spacing", type=float, required=True)
    other.add_argument("--partvtk", required=True)
    other.add_argument("--out", required=True)
    drawing = commands.add_parser("figure")
    drawing.add_argument("--runs", nargs="+", required=True)
    drawing.add_argument("--times", nargs="+", type=float, required=True)
    drawing.add_argument("--out", required=True)
    numbers = commands.add_parser("table")
    numbers.add_argument("--runs", nargs="+", required=True)
    numbers.add_argument("--reference", nargs="+", required=True)
    numbers.add_argument("--times", nargs="+", type=float, required=True)
    numbers.add_argument("--x-limit", type=float, default=0.85)
    arguments = parser.parse_args()
    return {"reduce-ours": reduce_ours, "reduce-dualsphysics": reduce_dualsphysics, "figure": figure,
            "table": table}[arguments.command](arguments)


if __name__ == "__main__":
    raise SystemExit(main())
