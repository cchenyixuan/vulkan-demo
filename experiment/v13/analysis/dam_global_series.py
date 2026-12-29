"""dam_global_series.py - time series of whole-tank quantities of the 3-D dam break in the tank of DualSPHysics'
CaseDambreak (this file called it the SPHERIC test 2 tank earlier; it is not, see spheric2_probes.py for that one), with
one definition for this solver and for DualSPHysics: for the part of a run where the flow is too irregular to compare
free-surface lines (after the water hits the obstacle and the end wall).

    reduce-ours           --series DIR --case CASE.yaml --out FILE.npz
    reduce-dualsphysics   --data-dir DIR --spacing DP --partvtk PartVTK.exe --out FILE.npz
    table                 --runs LABEL=FILE.npz [LABEL=FILE.npz ...] [--times T ...] [--every N]
    figure                --runs LABEL=FILE.npz [LABEL=FILE.npz ...] --out PREFIX

Per output time, over the fluid particles (coordinates from the inner faces of the tank, z up):

    fluid_particles          how many are left
    kinetic_energy           mean of |v|^2 / 2                                   (J/kg)
    potential_energy         g x mean height                                     (J/kg)
    centre_x, centre_z       centre of mass                                      (m)
    highest                  the highest particle                                (m)
    high_water               height below which 99.9 % of the particles lie      (m)
    fastest                  the largest speed                                   (m/s)
    in_walls                 particles more than half a spacing beyond an inner face of the tank (floor, side
                             walls, back and end wall): inside a wall or through it
    in_obstacle              particles inside the obstacle's box, more than half a spacing from each of its faces
                             (the box on the lattice: its faces rounded to whole spacings)
    end_wall_level           top of the water standing against the end wall: the 99 % height of the particles
                             within 4 spacings of it (0 when fewer than a full layer of 4 x 4 spacings is there) (m)
    pressure_<box>           mean pressure in a box / (rho0 g H), H = 0.3 m, nan when the box holds no particle:
        back_floor           x 0.05-0.20, |y - 0.12| < 0.05, z < 0.03        (under the column, at the floor)
        back_middle          the same x and y, z 0.12-0.15
        obstacle_front       x 0.86-0.90, y 0.24-0.36, z < 0.12              (the face the water hits first)
        end_floor            x 1.55-1.60, all y, z < 0.03                    (the foot of the end wall)

The pressure of a DualSPHysics particle is the Tait pressure of its density with the run's Cs0 (read from Run.out
next to the data folder). Its boundary particles sit on the planes 0 and the tank's size; the wall face is taken
half a spacing inside them, as for our walls."""
import argparse
import pathlib
import re
import subprocess
import tempfile

import numpy as np

REST_DENSITY = 1000.0
GRAVITY = 9.81
COLUMN_HEIGHT = 0.30
TANK_LENGTH = 1.6
TANK_WIDTH = 0.67
OBSTACLE_LOW = (0.9, 0.24)          # x, y of its corner; it stands on the floor
OBSTACLE_SIZE = (0.12, 0.12, 0.45)
PRESSURE_SCALE = REST_DENSITY * GRAVITY * COLUMN_HEIGHT
POLYTROPIC_POWER = 7.0
BOXES = {
    "back_floor":     ((0.05, 0.20), (0.07, 0.17), (-1.0, 0.03)),
    "back_middle":    ((0.05, 0.20), (0.07, 0.17), (0.12, 0.15)),
    "obstacle_front": ((0.86, 0.90), (0.24, 0.36), (-1.0, 0.12)),
    "end_floor":      ((1.55, 1.60), (-1.0, 2.0), (-1.0, 0.03)),
}
SCALARS = ("time", "fluid_particles", "kinetic_energy", "potential_energy", "centre_x", "centre_z", "highest",
           "high_water", "fastest", "in_walls", "in_obstacle", "end_wall_level") + tuple(f"pressure_{name}" for name in BOXES)


def frame_quantities(time_value: float, position: np.ndarray, velocity: np.ndarray, pressure: np.ndarray,
                     spacing: float, tank_length: float, tank_width: float) -> dict:
    """tank_length, tank_width: the inner size of the tank as the code built it (ours rounds it to whole cells)."""
    position = np.asarray(position, dtype=np.float64)
    speed_squared = np.sum(np.asarray(velocity, dtype=np.float64) ** 2, axis=1)
    near_end_wall = position[:, 0] > tank_length - 4.0 * spacing
    beyond = 0.5 * spacing
    in_walls = ((position[:, 0] < -beyond) | (position[:, 0] > tank_length + beyond) | (position[:, 1] < -beyond)
                | (position[:, 1] > tank_width + beyond) | (position[:, 2] < -beyond))
    obstacle_low = np.array([round(OBSTACLE_LOW[0] / spacing), round(OBSTACLE_LOW[1] / spacing)]) * spacing
    obstacle_high = obstacle_low + np.array([round(OBSTACLE_SIZE[0] / spacing), round(OBSTACLE_SIZE[1] / spacing)]) * spacing
    obstacle_top = round(OBSTACLE_SIZE[2] / spacing) * spacing
    in_obstacle = ((position[:, 0] > obstacle_low[0] + beyond) & (position[:, 0] < obstacle_high[0] - beyond)
                   & (position[:, 1] > obstacle_low[1] + beyond) & (position[:, 1] < obstacle_high[1] - beyond)
                   & (position[:, 2] < obstacle_top - beyond))
    full_layer = 4.0 * (tank_width / spacing) * 4.0          # one layer of 4 spacings against the wall, 4 spacings deep
    result = {
        "time": time_value,
        "fluid_particles": position.shape[0],
        "kinetic_energy": 0.5 * float(speed_squared.mean()),
        "potential_energy": GRAVITY * float(position[:, 2].mean()),
        "centre_x": float(position[:, 0].mean()),
        "centre_z": float(position[:, 2].mean()),
        "highest": float(position[:, 2].max()),
        "high_water": float(np.percentile(position[:, 2], 99.9)),
        "fastest": float(np.sqrt(speed_squared.max())),
        "in_walls": int(in_walls.sum()),
        "in_obstacle": int(in_obstacle.sum()),
        "end_wall_level": (float(np.percentile(position[near_end_wall, 2], 99.0))
                           if near_end_wall.sum() >= full_layer else 0.0),
    }
    for name, ((x_low, x_high), (y_low, y_high), (z_low, z_high)) in BOXES.items():
        inside = ((position[:, 0] > x_low) & (position[:, 0] < x_high) & (position[:, 1] > y_low)
                  & (position[:, 1] < y_high) & (position[:, 2] > z_low) & (position[:, 2] < z_high))
        result[f"pressure_{name}"] = (float(np.asarray(pressure, dtype=np.float64)[inside].mean()) / PRESSURE_SCALE
                                      if inside.any() else float("nan"))
    return result


def collect(frames, spacing: float, out: str, tank_length: float = TANK_LENGTH, tank_width: float = TANK_WIDTH) -> int:
    rows = {name: [] for name in SCALARS}
    for time_value, position, velocity, pressure in frames:
        values = frame_quantities(time_value, position, velocity, pressure, spacing, tank_length, tank_width)
        for name in SCALARS:
            rows[name].append(values[name])
        print(f"  t = {time_value:.4f} s: {values['fluid_particles']} fluid particles, kinetic energy "
              f"{values['kinetic_energy']:.4f} J/kg, highest {values['highest']:.3f} m", flush=True)
    np.savez_compressed(out, spacing=np.float64(spacing), **{name: np.asarray(column) for name, column in rows.items()})
    return 0


def reduce_ours(arguments) -> int:
    import yaml
    case_path = pathlib.Path(arguments.case)
    physics = yaml.safe_load(case_path.read_text(encoding="utf-8"))["physics"]
    spacing = 2.0 * float(physics["particle_radius"])
    time_step = float(physics["cfl"]) * float(physics["h"]) / float(physics["speed_of_sound"])
    wall = np.load(case_path.parent / "wall.npy", mmap_mode="r")[:, 0:3]
    # 4 wall layers: the inner face is half a spacing inside the innermost layer
    origin = np.asarray(wall.min(axis=0), dtype=np.float64) + 3.5 * spacing
    # the tank's inner size on the lattice: the walls' extent less the two walls
    tank_length = float(wall[:, 0].max() - wall[:, 0].min()) - 7.0 * spacing
    tank_width = float(wall[:, 1].max() - wall[:, 1].min()) - 7.0 * spacing

    def frames():
        for path in sorted(pathlib.Path(arguments.series).glob("step_*.npz")):
            with np.load(path) as stored:
                fluid = stored["material"] == 0
                yield (int(path.stem.split("_")[1]) * time_step, stored["position"][fluid].astype(np.float64) - origin,
                       stored["velocity"][fluid], stored["pressure"][fluid])

    print(f"[dam] tank {tank_length:.4f} x {tank_width:.4f} m on the lattice, spacing {spacing:g} m", flush=True)
    return collect(frames(), spacing, arguments.out, tank_length, tank_width)


def reduce_dualsphysics(arguments) -> int:
    data_directory = pathlib.Path(arguments.data_dir)
    run_log = (data_directory.parent / "Run.out").read_text(encoding="utf-8", errors="replace")
    speed_of_sound = float(re.search(r"^Cs0=([0-9.eE+-]+)", run_log, flags=re.MULTILINE).group(1))
    eos_constant = speed_of_sound ** 2 * REST_DENSITY / POLYTROPIC_POWER
    parts = sorted(int(path.stem.split("_")[1]) for path in data_directory.glob("Part_????.bi4"))

    def frames():
        for part in parts:
            with tempfile.TemporaryDirectory(prefix="dam_part_") as scratch:
                prefix = pathlib.Path(scratch) / "fluid"
                completed = subprocess.run([arguments.partvtk, "-dirdata", str(data_directory), "-savecsv",
                                            str(prefix), "-onlytype:-all,+fluid", "-vars:-all,+vel,+rhop",
                                            f"-first:{part}", f"-last:{part}"], capture_output=True, text=True)
                csv_path = pathlib.Path(scratch) / f"fluid_{part:04d}.csv"
                if completed.returncode != 0 or not csv_path.exists():
                    raise RuntimeError(f"PartVTK failed for part {part}: {completed.stdout[-300:]}")
                with open(csv_path, encoding="utf-8", errors="replace") as handle:
                    handle.readline()
                    time_value = float(handle.readline().split(";")[0])
                    handle.readline()
                    header = [name.strip() for name in handle.readline().split(";")]
                wanted = [0, 1, 2, header.index("Vel.x [m/s]"), header.index("Vel.y [m/s]"),
                          header.index("Vel.z [m/s]"), header.index("Rhop [kg/m^3]")]
                table = np.loadtxt(csv_path, delimiter=";", skiprows=4, usecols=wanted)
            pressure = eos_constant * ((table[:, 6] / REST_DENSITY) ** POLYTROPIC_POWER - 1.0)
            yield time_value, table[:, 0:3] - 0.5 * arguments.spacing, table[:, 3:6], pressure

    print(f"[dam] {data_directory}: Cs0 = {speed_of_sound:.5f} m/s, {len(parts)} parts", flush=True)
    return collect(frames(), arguments.spacing, arguments.out)


def load_runs(items) -> list:
    runs = []
    for item in items:
        label, path = item.split("=", 1)
        with np.load(path) as stored:
            runs.append((label, {key: stored[key] for key in stored.files}))
    return runs


def table(arguments) -> int:
    """Markdown: one block per quantity, one row per run, one column per time (the frame nearest to it)."""
    runs = load_runs(arguments.runs)
    times = arguments.times or [float(value) for value in runs[0][1]["time"][::arguments.every]]
    formats = {"fluid_particles": "{:.0f}", "kinetic_energy": "{:.4f}", "potential_energy": "{:.4f}",
               "centre_x": "{:.4f}", "centre_z": "{:.4f}", "highest": "{:.3f}", "high_water": "{:.3f}",
               "fastest": "{:.2f}", "in_walls": "{:.0f}", "in_obstacle": "{:.0f}", "end_wall_level": "{:.3f}"}
    for name in SCALARS[1:]:
        print(f"\n{name}\n")
        print("| run | " + " | ".join(f"{wanted:.3f} s" for wanted in times) + " |")
        print("|---|" + "---|" * len(times))
        for label, data in runs:
            frames = [int(np.argmin(np.abs(data["time"] - wanted))) for wanted in times]
            cells = [formats.get(name, "{:.3f}").format(float(data[name][frame]))
                     if abs(float(data["time"][frame]) - wanted) < 0.02 else "–" for frame, wanted in zip(frames, times)]
            print(f"| {label} | " + " | ".join(cells) + " |")
    return 0


def figure(arguments) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8b5fbf", "#5b6770", "#c2405a"]
    styles = ["-", "--", "-", "-.", ":", "--", "-"]
    runs = load_runs(arguments.runs)
    panels = [("kinetic_energy", "kinetic energy (J/kg)"), ("potential_energy", "potential energy (J/kg)"),
              ("centre_x", "centre of mass, $x$ (m)"), ("high_water", "99.9 % height (m)"),
              ("end_wall_level", "water level at the end wall (m)"), ("fluid_particles", "fluid particles / initial"),
              ("pressure_back_floor", r"$p / \rho_0 g H$, floor under the column"),
              ("pressure_obstacle_front", r"$p / \rho_0 g H$, front of the obstacle")]
    figure_object, axes = plt.subplots(4, 2, figsize=(7.4, 8.6), sharex=True)
    for axis, (name, title) in zip(axes.ravel(), panels):
        for index, (label, data) in enumerate(runs):
            values = np.asarray(data[name], dtype=np.float64)
            if name == "fluid_particles":
                values = values / values[0]
            axis.plot(data["time"], values, color=colours[index % len(colours)],
                      linestyle=styles[index % len(styles)], linewidth=1.3, label=label)
        axis.set_title(title, fontsize=9, loc="left")
        axis.grid(color="#e4e4e0", linewidth=0.6)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("$t$ (s)")
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.16), ncol=len(runs), frameon=False, fontsize=8.5)
    figure_object.tight_layout()
    for extension in ("png", "pdf"):
        figure_object.savefig(f"{arguments.out}_global.{extension}", dpi=200)
    plt.close(figure_object)
    print(f"[dam] figure {arguments.out}_global", flush=True)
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
    numbers = commands.add_parser("table")
    numbers.add_argument("--runs", nargs="+", required=True)
    numbers.add_argument("--times", nargs="+", type=float, default=None)
    numbers.add_argument("--every", type=int, default=4, help="without --times: every N-th frame of the first run")
    drawing = commands.add_parser("figure")
    drawing.add_argument("--runs", nargs="+", required=True)
    drawing.add_argument("--out", required=True)
    arguments = parser.parse_args()
    return {"reduce-ours": reduce_ours, "reduce-dualsphysics": reduce_dualsphysics, "table": table,
            "figure": figure}[arguments.command](arguments)


if __name__ == "__main__":
    raise SystemExit(main())
