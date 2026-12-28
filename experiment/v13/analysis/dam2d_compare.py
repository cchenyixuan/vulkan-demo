"""dam2d_compare.py - the 2-D dam break (utils/geometry/_demo_dambreak2d_case.py; DualSPHysics' CaseDambreakVal2D)
from particle positions, with one definition for this solver, for DualSPHysics and against the measured tip position.

    reduce-ours           --series DIR --case CASE.yaml --out FILE.npz
    reduce-dualsphysics   --data-dir DIR --spacing DP --partvtk PartVTK.exe --out FILE.npz
    figure                --runs LABEL=FILE.npz [...] [--experiment FILE.txt] --times T [T ...] --out PREFIX
    table                 --runs LABEL=FILE.npz [...] [--experiment FILE.txt]

The definition (the same for every code). Coordinates start at the inner faces of the tank, x along the floor,
"height" up. The fluid particles are counted in cells of 2 x 2 spacings; a cell is wet when it holds at least half
the particles of the rest lattice. The free surface over a column is the top of the longest unbroken run of wet
cells of that column (spray and thin tongues above a gap are left out). The tip is the far end of the water body
that starts at the back wall: the last wet column before the first gap of more than one dry column.

Per frame also: number of fluid particles, kinetic energy per unit mass, the highest particle, the largest speed.

--experiment: a text file with two columns after its header lines, time (s) and tip position (m); DualSPHysics
ships the tip positions of Koshizuka & Oka (1996) scaled to its CaseDambreakVal2D in this form."""
import argparse
import pathlib
import subprocess
import tempfile

import numpy as np

CELL_IN_SPACINGS = 2.0
WET_FRACTION = 0.5


def frame_quantities(planar: np.ndarray, velocity: np.ndarray, spacing: float, columns: int, rows: int) -> dict:
    """planar: (N, 2) positions (x, height) from the inner faces."""
    cell = CELL_IN_SPACINGS * spacing
    column = np.floor(planar[:, 0] / cell).astype(np.int64)
    row = np.floor(planar[:, 1] / cell).astype(np.int64)
    inside = (column >= 0) & (column < columns) & (row >= 0) & (row < rows)
    count = np.bincount(column[inside] * rows + row[inside], minlength=columns * rows).reshape(columns, rows)
    wet = count >= WET_FRACTION * CELL_IN_SPACINGS ** 2
    surface = np.zeros(columns)
    for column_index in range(columns):
        padded = np.concatenate(([False], wet[column_index], [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        if edges.size:
            starts, ends = edges[0::2], edges[1::2]
            surface[column_index] = ends[int(np.argmax(ends - starts))] * cell
    last = -1
    for column_index in range(columns):
        if surface[column_index] > 0.0:
            last = column_index
        elif column_index - last > 1:
            break
    speed_squared = np.sum(np.asarray(velocity, dtype=np.float64) ** 2, axis=1)
    return {"surface": surface, "tip": (last + 1) * cell if last >= 0 else 0.0,
            "fluid_particles": planar.shape[0], "kinetic_energy": 0.5 * float(speed_squared.mean()),
            "highest": float(planar[:, 1].max()), "fastest": float(np.sqrt(speed_squared.max()))}


def collect(frames, spacing: float, tank_length: float, tank_height: float, out: str) -> int:
    cell = CELL_IN_SPACINGS * spacing
    # whole cells; the lengths come from float32 particle positions, hence the tolerance
    columns, rows = int(np.ceil(tank_length / cell - 1e-3)), int(np.ceil(tank_height / cell - 1e-3))
    result = {name: [] for name in ("time", "surface", "tip", "fluid_particles", "kinetic_energy", "highest",
                                    "fastest")}
    for time_value, planar, velocity in frames:
        values = frame_quantities(planar, velocity, spacing, columns, rows)
        result["time"].append(time_value)
        for name, value in values.items():
            result[name].append(value)
        print(f"  t = {time_value:.4f} s: {values['fluid_particles']} fluid particles, tip {values['tip']:.3f} m",
              flush=True)
    np.savez_compressed(out, spacing=np.float64(spacing), x=(np.arange(columns) + 0.5) * cell,
                        **{name: np.asarray(values) for name, values in result.items()})
    return 0


def reduce_ours(arguments) -> int:
    import yaml
    case_path = pathlib.Path(arguments.case)
    physics = yaml.safe_load(case_path.read_text(encoding="utf-8"))["physics"]
    spacing = 2.0 * float(physics["particle_radius"])
    time_step = float(physics["cfl"]) * float(physics["h"]) / float(physics["speed_of_sound"])
    wall = np.asarray(np.load(case_path.parent / "wall.npy", mmap_mode="r")[:, 0:2], dtype=np.float64)
    layers = int(round(float(physics["h"]) / spacing))                # the walls are h thick
    origin = wall.min(axis=0) + (layers - 0.5) * spacing              # the inner faces
    tank_length = wall[:, 0].max() - wall[:, 0].min() - (2 * layers - 1) * spacing
    tank_height = wall[:, 1].max() + 0.5 * spacing - origin[1]

    def frames():
        initial = np.asarray(np.load(case_path.parent / "fluid.npy", mmap_mode="r")[:, 0:2], dtype=np.float64)
        yield 0.0, initial - origin, np.zeros((initial.shape[0], 2))
        for path in sorted(pathlib.Path(arguments.series).glob("step_*.npz")):
            with np.load(path) as stored:
                fluid = stored["material"] == 0
                yield (int(path.stem.split("_")[1]) * time_step,
                       stored["position"][fluid][:, 0:2].astype(np.float64) - origin, stored["velocity"][fluid][:, 0:2])

    print(f"[dam2d] tank {tank_length:.3f} x {tank_height:.3f} m, spacing {spacing:g} m", flush=True)
    return collect(frames(), spacing, tank_length, tank_height, arguments.out)


def reduce_dualsphysics(arguments) -> int:
    data_directory = pathlib.Path(arguments.data_dir)
    parts = sorted(int(path.stem.split("_")[1]) for path in data_directory.glob("Part_????.bi4"))

    def frames():
        for part in parts:
            with tempfile.TemporaryDirectory(prefix="dam2d_part_") as scratch:
                prefix = pathlib.Path(scratch) / "fluid"
                completed = subprocess.run([arguments.partvtk, "-dirdata", str(data_directory), "-savecsv",
                                            str(prefix), "-onlytype:-all,+fluid", "-vars:-all,+vel",
                                            f"-first:{part}", f"-last:{part}"], capture_output=True, text=True)
                csv_path = pathlib.Path(scratch) / f"fluid_{part:04d}.csv"
                if completed.returncode != 0 or not csv_path.exists():
                    raise RuntimeError(f"PartVTK failed for part {part}: {completed.stdout[-300:]}")
                with open(csv_path, encoding="utf-8", errors="replace") as handle:
                    handle.readline()
                    time_value = float(handle.readline().split(";")[0])
                    handle.readline()
                    header = [name.strip() for name in handle.readline().split(";")]
                wanted = [0, 2, header.index("Vel.x [m/s]"), header.index("Vel.z [m/s]")]
                table = np.loadtxt(csv_path, delimiter=";", skiprows=4, usecols=wanted, ndmin=2)
            # its plane is x-z; the boundary particles sit on the planes 0 and the tank's size: the wall face is
            # taken half a spacing inside them, as for our walls
            yield time_value, table[:, 0:2] - 0.5 * arguments.spacing, table[:, 2:4]

    return collect(frames(), arguments.spacing, arguments.tank_length, arguments.tank_height, arguments.out)


def load_runs(items) -> list:
    runs = []
    for item in items:
        label, path = item.split("=", 1)
        with np.load(path) as stored:
            runs.append((label, {key: stored[key] for key in stored.files}))
    return runs


def load_experiment(path) -> np.ndarray:
    rows = []
    for line in pathlib.Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        try:
            rows.append((float(fields[0]), float(fields[1])))
        except (ValueError, IndexError):
            continue
    return np.array(rows)


def table(arguments) -> int:
    runs = load_runs(arguments.runs)
    experiment = load_experiment(arguments.experiment) if arguments.experiment else None
    if experiment is not None:
        print("\ntip position (m) at the measured times (linear in time between frames)\n")
        print("| t (s) | measured | " + " | ".join(label for label, _ in runs) + " |")
        print("|---|---|" + "---|" * len(runs))
        differences = {label: [] for label, _ in runs}
        for time_value, measured in experiment:
            cells = []
            for label, data in runs:
                if time_value > data["time"][-1]:
                    cells.append("–")
                    continue
                value = float(np.interp(time_value, data["time"], data["tip"]))
                differences[label].append(value - measured)
                cells.append(f"{value:.3f} ({value - measured:+.3f})")
            print(f"| {time_value:.3f} | {measured:.3f} | " + " | ".join(cells) + " |")
        print("| rms / mean difference | | " + " | ".join(
            f"{np.sqrt(np.mean(np.square(values))):.3f} / {np.mean(values):+.3f}" if values else "–"
            for values in differences.values()) + " |")
    print("\nper run: frames, fluid particles first -> last, largest speed, highest particle\n")
    for label, data in runs:
        print(f"- {label}: {data['time'].size} frames to t = {float(data['time'][-1]):.3f} s; fluid particles "
              f"{int(data['fluid_particles'][0])} -> {int(data['fluid_particles'][-1])}; largest speed "
              f"{float(data['fastest'].max()):.2f} m/s; highest particle {float(data['highest'].max()):.3f} m")
    return 0


def figure(arguments) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8b5fbf", "#5b6770", "#c2405a"]
    styles = ["-", "--", "-", "-.", ":", "--", "-"]
    runs = load_runs(arguments.runs)
    figure_object, axis = plt.subplots(figsize=(5.2, 3.6))
    for index, (label, data) in enumerate(runs):
        axis.plot(data["time"], data["tip"], color=colours[index % len(colours)],
                  linestyle=styles[index % len(styles)], linewidth=1.3, label=label)
    if arguments.experiment:
        experiment = load_experiment(arguments.experiment)
        axis.plot(experiment[:, 0], experiment[:, 1], linestyle="none", marker="o", markersize=4.5,
                  markerfacecolor="white", markeredgecolor="#22262b", label=arguments.experiment_label)
        axis.set_xlim(0.0, 1.15 * float(experiment[-1, 0]))
    axis.set_xlabel("$t$ (s)")
    axis.set_ylabel("tip position (m)")
    axis.grid(color="#e4e4e0", linewidth=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.legend(frameon=False, fontsize=8)
    figure_object.tight_layout()
    for extension in ("png", "pdf"):
        figure_object.savefig(f"{arguments.out}_tip.{extension}", dpi=200)
    plt.close(figure_object)
    if arguments.times:
        figure_object, axes = plt.subplots(len(arguments.times), 1, sharex=True, squeeze=False,
                                           figsize=(7.2, 1.75 * len(arguments.times) + 0.9))
        for axis, wanted in zip(axes[:, 0], arguments.times):
            frame_times = []
            for index, (label, data) in enumerate(runs):
                frame = int(np.argmin(np.abs(data["time"] - wanted)))
                frame_times.append(f"{float(data['time'][frame]):.3f}")
                axis.step(data["x"], data["surface"][frame], where="mid", color=colours[index % len(colours)],
                          linestyle=styles[index % len(styles)], linewidth=1.3, label=label)
            axis.set_ylabel("surface (m)")
            # the frames nearest to the wanted time, in the order of the legend
            axis.text(0.985, 0.92, f"$t$ = {wanted:.2f} s (frames at {' / '.join(frame_times)} s)",
                      transform=axis.transAxes, ha="right", va="top", fontsize=8.5)
            axis.grid(axis="y", color="#e4e4e0", linewidth=0.6)
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
        axes[-1, 0].set_xlabel("$x$ (m)")
        axes[0, 0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=len(runs), frameon=False, fontsize=8.5)
        figure_object.tight_layout()
        for extension in ("png", "pdf"):
            figure_object.savefig(f"{arguments.out}_surface.{extension}", dpi=200)
        plt.close(figure_object)
    print(f"[dam2d] figures {arguments.out}_tip, {arguments.out}_surface", flush=True)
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
    other.add_argument("--tank-length", type=float, default=4.0)
    other.add_argument("--tank-height", type=float, default=3.0)
    other.add_argument("--out", required=True)
    drawing = commands.add_parser("figure")
    drawing.add_argument("--runs", nargs="+", required=True)
    drawing.add_argument("--experiment", default=None)
    drawing.add_argument("--experiment-label", default="Koshizuka & Oka (1996), measured")
    drawing.add_argument("--times", nargs="*", type=float, default=[])
    drawing.add_argument("--out", required=True)
    numbers = commands.add_parser("table")
    numbers.add_argument("--runs", nargs="+", required=True)
    numbers.add_argument("--experiment", default=None)
    arguments = parser.parse_args()
    return {"reduce-ours": reduce_ours, "reduce-dualsphysics": reduce_dualsphysics, "figure": figure,
            "table": table}[arguments.command](arguments)


if __name__ == "__main__":
    raise SystemExit(main())
