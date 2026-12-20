"""
micropolar_dipole_visible.py - the round of visible differences (2026-12-20 evening, claude/micropolar_mechanism_report.md
section 15): the dipole runs of micropolar_dipole.VISIBLE_RUNS (l towards the primary vortex's radius W / 10, Theta
growing as l^2; newt_mk: the Newtonian fluid of viscosity mu + kappa) against the Newtonian control of the same
resolution (control_n500 / control_n1000, viscosity mu + kappa / 2, Re = 625).

    table      the runs of the round that have finished and the reference runs
               -> claude/micropolar_crossing/dipole_visible.json
    quicklook  <run> [<run> ...]: twelve times in the layout of the thesis's figure 6.15 (figures/ch6/scripts/
               fig_dipole_evolution.py of the thesis): each panel the box x / W from -1 to 1 for |y| / W up to 0.7, the
               upper half the control of the run's resolution, the lower half the run's own upper half reflected about
               y = 0 with the sign of the vorticity changed; linear colour, saturated at +-150 U / W; the nodes averaged
               to 0.004 W as in the thesis's figure -> claude/thesis_data/ch6_micropolar/quicklook_visible_<run>.png

What a row holds:

    the measures of micropolar_dipole_sensitivity.describe (as the runs of the sensitivity round): E(t), Z(t) and its
        maxima in the two collision windows, the largest wall vorticity (x = W, particle fit), the tracked primary
        vortex, S(t), the energy account with the exchange X integrated to the first maximum t_1 (interior and wall
        layer of 3 l; for the runs of this round also the fixed layer of 0.06 W), E(1); and the changes against the
        control (micropolar_dipole_sensitivity.against);
    at FIELD_TIMES, from the stored vorticity (the grid of one particle spacing), on the upper half y > 0:
        rms(omega - omega_N) / rms(omega_N), omega_N the control's field at the same time;
        the primary vortex's centre: the tracked positive extremum of the samples (primary_trajectory: followed from
            (0, 0.1 W), off the walls by 0.03 W), and its distance to the control's;
        the secondary vortex (x > 0.5 W, omega < 0, the sign opposite to the primary): the largest |omega| there and
            its node ("largest", which can be the wall's boundary layer), and the strongest local extremum (5 x 5
            nodes) farther than 0.03 W from every wall ("off_wall");
        the area where omega > 50 U / W and where omega < -50 U / W.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import micropolar_dipole as dipole                              # noqa: E402
from experiment.wall_crossing import micropolar_dipole_sensitivity as sensitivity             # noqa: E402

TABLE = REPOSITORY_ROOT / "claude" / "micropolar_crossing" / "dipole_visible.json"
FIGURES = REPOSITORY_ROOT / "claude" / "thesis_data" / "ch6_micropolar"
CONTROLS = {500: "control_n500", 1000: "control_n1000"}
REFERENCE_RUNS = ("control_n500", "mp_l50_n500", "mp_l25_n500", "control_n1000", "mp_l50_n1000",
                  "mp_l50_k10_n1000")
FIELD_TIMES = (0.35, 0.45, 0.5, 0.65, 0.8, 1.0)
FIGURE_TIMES = (0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.65, 0.8, 1.0)
AREA_LEVEL = 50.0                      # U / W
SECONDARY_X = 0.5                      # W: the secondary vortex is looked for at x > this
WALL_MARGIN = 0.03                     # W
COLOUR_LIMIT = 150.0                   # U / W
HALF_HEIGHT = 0.7                      # |y| / W drawn
FIGURE_SPACING = 0.004                 # W: the nodes of the quick-look figure (as the thesis's figure 6.15)


def label_of(name: str) -> str | None:
    """The log directory of a run: its name, or the name with _k2 (two cards); None when it has not finished."""
    for label in (name, f"{name}_k2"):
        if (dipole.run_directory(label) / "summary.json").exists():
            return label
    return None


def field_at(name: str, label: str, moment: float) -> np.ndarray:
    """The vorticity on the cell-centred nodes (index 0 = x) at `moment`; t = 0 from the analytic fields."""
    p = dipole.parameters(name)
    if moment == 0.0:
        grid = dipole.Grid(p["resolution"])
        x, y = np.meshgrid(grid.axis, grid.axis, indexing="ij")
        return dipole.analytic_fields(x, y)["vorticity"]
    step = int(round(moment / p["timestep"]))
    with np.load(dipole.run_directory(label) / "fields" / f"field_{step:08d}.npz") as stored:
        if abs(float(stored["time"]) - moment) > 1e-6:
            raise ValueError(f"{label}: field at t = {float(stored['time'])}, wanted {moment}")
        return stored["vorticity"].astype(np.float64)


def secondary_of(upper: np.ndarray, axis: np.ndarray, upper_axis: np.ndarray) -> dict:
    """The secondary vortex of the upper half (x > SECONDARY_X, omega < 0): the largest |omega| and its node, and the
    strongest local extremum off the walls."""
    from scipy.ndimage import minimum_filter
    region = axis[:, None] > SECONDARY_X
    negative = np.where(region & (upper < 0.0), upper, 0.0)
    index = np.unravel_index(int(np.argmin(negative)), negative.shape)
    result = {"largest": {"vorticity": float(negative[index]), "x": float(axis[index[0]]),
                          "y": float(upper_axis[index[1]])}
              if negative[index] < 0.0 else None}
    local = (negative == minimum_filter(negative, size=5, mode="nearest")) & (negative < 0.0)
    off_wall = ((axis[:, None] < dipole.HALF_WIDTH - WALL_MARGIN) & (upper_axis[None, :] > WALL_MARGIN)
                & (upper_axis[None, :] < dipole.HALF_WIDTH - WALL_MARGIN))
    candidates = np.nonzero(local & off_wall)
    if candidates[0].size:
        strongest = int(np.argmin(negative[candidates]))
        column, row = candidates[0][strongest], candidates[1][strongest]
        result["off_wall"] = {"vorticity": float(negative[column, row]), "x": float(axis[column]),
                              "y": float(upper_axis[row])}
    else:
        result["off_wall"] = None
    return result


def field_measures(name: str, label: str, control_label: str, trajectory: dict, control_trajectory: dict) -> dict:
    """The measures at FIELD_TIMES (module docstring) of a run against its control."""
    p = dipole.parameters(name)
    resolution = p["resolution"]
    grid = dipole.Grid(resolution)
    cell = grid.spacing ** 2
    upper_axis = grid.axis[resolution:]
    control_name = CONTROLS[resolution]
    result = {}
    for moment in FIELD_TIMES:
        field = field_at(name, label, moment)[:, resolution:]
        control = field_at(control_name, control_label, moment)[:, resolution:]
        entry = {"rms_difference_over_control": float(np.sqrt(((field - control) ** 2).sum() / (control ** 2).sum())),
                 "area_positive": float(cell * (field > AREA_LEVEL).sum()),
                 "area_negative": float(cell * (field < -AREA_LEVEL).sum()),
                 "largest_vorticity": float(np.abs(field).max())}
        entry["secondary"] = secondary_of(field, grid.axis, upper_axis)
        mine, theirs = trajectory.get(moment), control_trajectory.get(moment)
        entry["primary"] = mine
        entry["primary_distance_to_control"] = (None if mine is None or theirs is None else
                                                math.hypot(mine["x"] - theirs["x"], mine["y"] - theirs["y"]))
        result[str(moment)] = entry
    return result


def tracked(label: str) -> dict:
    """moment -> the tracked primary vortex {x, y, vorticity} at FIELD_TIMES (None where it is lost)."""
    samples = dipole.load_run(label)["samples"]
    times = np.asarray(samples["time"], dtype=np.float64)
    rows = sensitivity.primary_trajectory(samples)
    result = {}
    for moment in FIELD_TIMES:
        index = int(np.argmin(np.abs(times - moment)))
        if abs(times[index] - moment) < 1e-6 and np.isfinite(rows[index, 0]):
            result[moment] = {"x": float(rows[index, 0]), "y": float(rows[index, 1]),
                              "vorticity": float(rows[index, 2])}
        else:
            result[moment] = None
    return result


def fixed_layer_exchange(samples: dict, until: float) -> dict | None:
    """X of the fixed wall layer (0.06 W) and its interior integrated from 0 to `until`; X(0) = 0 (w(0) = omega / 2,
    or c = 0)."""
    if "exchange_wall_fixed" not in samples:
        return None
    times = np.asarray(samples["time"], dtype=np.float64)
    chosen = times <= until + 1e-9
    result = {}
    for region in ("wall_fixed", "interior_fixed"):
        values = np.array(samples[f"exchange_{region}"], dtype=np.float64)
        values[0] = 0.0
        result[f"exchange_{region}"] = float(np.trapezoid(values[chosen], times[chosen]))
    return result


def series_entry(samples: dict, trajectory_rows: np.ndarray) -> dict:
    """The series a reader may want to plot (JSON-ready)."""
    keys = ("time", "energy", "kinetic_energy", "spin_energy", "enstrophy", "palinstrophy")
    entry = {key: np.asarray(samples[key], dtype=np.float64).round(8).tolist() for key in keys}
    entry["wall_vorticity_largest"] = np.nanmax(np.abs(np.asarray(samples["wall_fit_vorticity"], dtype=np.float64)),
                                                axis=1).round(4).tolist()
    entry["primary_x"] = trajectory_rows[:, 0].round(5).tolist()
    entry["primary_y"] = trajectory_rows[:, 1].round(5).tolist()
    entry["primary_vorticity"] = trajectory_rows[:, 2].round(3).tolist()
    return entry


def row_of(name: str, label: str, control_row: dict | None) -> dict:
    row = sensitivity.describe(label)
    run = dipole.load_run(label)
    samples, p = run["samples"], run["summary"]["parameters"]
    row["run"] = name
    row["spin_end"] = float(samples["spin_energy"][-1])
    row["initial_spin_over_kinetic"] = row["initial"]["spin_energy"] / row["initial"]["kinetic_energy"]
    row["spin_largest"] = [float(samples["time"][int(np.argmax(samples["spin_energy"]))]),
                           float(np.max(samples["spin_energy"]))]
    row["wall_layer"] = (p.get("wall_layer") or dipole.WALL_LAYER_LENGTHS
                         * (p["length"] or dipole.CONTROL_LENGTH * dipole.HALF_WIDTH))
    first = row["enstrophy_peaks"][0]
    if first is not None:
        row["exchange_fixed_layer_to_first_peak"] = fixed_layer_exchange(samples, first[0])
    if row["kind"] == "micropolar":
        row["micro_inertia_over_length_square"] = p["micro_inertia"] / p["length"] ** 2
    row["series"] = series_entry(samples, sensitivity.primary_trajectory(samples))
    if control_row is not None and label != control_row["name"]:
        row["against_control"] = sensitivity.against(row, control_row)
    return row


def command_table(arguments) -> int:
    names = [name for name in REFERENCE_RUNS] + [name for name in dipole.VISIBLE_RUNS]
    labels = {name: label_of(name) for name in names}
    rows = {}
    control_rows = {}
    for resolution, control in CONTROLS.items():
        if labels.get(control):
            control_rows[resolution] = row_of(control, labels[control], None)
    trajectories = {resolution: tracked(labels[control]) for resolution, control in CONTROLS.items()
                    if labels.get(control)}
    for name in names:
        label = labels[name]
        if label is None:
            print(f"[micropolar_dipole_visible] {name}: not finished, left out")
            continue
        resolution = dipole.parameters(name)["resolution"]
        control = CONTROLS[resolution]
        row = control_rows[resolution] if name == control else row_of(name, label, control_rows[resolution])
        row["fields"] = field_measures(name, label, labels[control], tracked(label), trajectories[resolution])
        rows[name] = row
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(json.dumps({"controls": CONTROLS, "field_times": list(FIELD_TIMES), "area_level": AREA_LEVEL,
                                 "secondary_x": SECONDARY_X, "wall_margin": WALL_MARGIN, "runs": rows}, indent=1),
                     encoding="utf-8", newline="\n")
    print_table(rows)
    print(f"[micropolar_dipole_visible] {TABLE.relative_to(REPOSITORY_ROOT)}")
    return 0


def print_table(rows: dict) -> None:
    print(f"{'run':>18} {'S0/K0':>6} | {'t1':>6} {'Z1':>6} {'dZ1%':>6} {'dt1':>7} | {'t2':>6} {'Z2':>6} {'dt2':>7} | "
          f"{'wall':>6} {'dw%':>6} | {'E(1)':>6} {'K(1)':>6} {'S(1)':>7} | {'X int/wall (3l)':>17} | "
          f"{'X int/wall (0.06)':>17}")
    for name, row in rows.items():
        first, second = row["enstrophy_peaks"]
        entry = row.get("against_control", {})
        change1, change2 = entry.get("enstrophy_peak_1"), entry.get("enstrophy_peak_2")
        account = row.get("account", {}).get("to_first_peak")
        fixed = row.get("exchange_fixed_layer_to_first_peak")
        print(f"{name:>18} {row['initial_spin_over_kinetic'] if 'initial_spin_over_kinetic' in row else 0.0:6.2f} | "
              + (f"{first[0]:6.4f} {first[1]:6.1f} " if first else f"{'none':>13} ")
              + (f"{100 * change1['value_change']:+6.1f} {change1['time_difference']:+7.4f} | " if change1
                 else f"{'':>6} {'':>7} | ")
              + (f"{second[0]:6.4f} {second[1]:6.1f} " if second else f"{'none':>13} ")
              + (f"{change2['time_difference']:+7.4f} | " if change2 else f"{'':>7} | ")
              + f"{row['wall_vorticity_largest']:6.0f} "
              + (f"{100 * entry['wall_vorticity_change']:+6.1f} | " if entry else f"{'':>6} | ")
              + f"{row['energy_end']:6.4f} {row['energy_end'] - row.get('spin_end', 0.0):6.4f} "
                f"{row.get('spin_end', 0.0):7.4f} | "
              + (f"{account['exchange_interior']:+8.4f}/{account['exchange_wall']:+8.4f} | " if account
                 else f"{'':>17} | ")
              + (f"{fixed['exchange_interior_fixed']:+8.4f}/{fixed['exchange_wall_fixed']:+8.4f}" if fixed else ""))
    print(f"\n{'run':>18} {'t':>5} | {'rms dw':>7} | {'x_c':>6} {'y_c':>6} {'dist':>6} | "
          f"{'sec max':>8} {'x':>6} {'y':>6} | {'sec off':>8} {'x':>6} {'y':>6} | {'A+':>7} {'A-':>7}")
    for name, row in rows.items():
        for moment, entry in row["fields"].items():
            primary, secondary = entry["primary"], entry["secondary"]
            largest, off_wall = secondary["largest"], secondary["off_wall"]
            distance = entry["primary_distance_to_control"]
            print(f"{name:>18} {float(moment):5.2f} | {entry['rms_difference_over_control']:7.3f} | "
                  + (f"{primary['x']:6.3f} {primary['y']:6.3f} " if primary else f"{'lost':>13} ")
                  + (f"{distance:6.3f} | " if distance is not None else f"{'':>6} | ")
                  + (f"{largest['vorticity']:8.1f} {largest['x']:6.3f} {largest['y']:6.3f} | " if largest
                     else f"{'none':>22} | ")
                  + (f"{off_wall['vorticity']:8.1f} {off_wall['x']:6.3f} {off_wall['y']:6.3f} | " if off_wall
                     else f"{'none':>22} | ")
                  + f"{entry['area_positive']:7.4f} {entry['area_negative']:7.4f}")


# ------------------------------------------------------------------------------------------------ quick look
def describe_run(name: str) -> str:
    """The label of the lower half of a quick-look figure."""
    p = dipole.parameters(name)
    if p["kind"] == "newtonian":
        if name.startswith("newt_mk"):
            return "Newtonian, " + rf"$\mu+\kappa$" + "\n" + rf"($\kappa/\mu={p['coupling_ratio']:g}$)"
        return "Newtonian"
    length = p["length"] / dipole.HALF_WIDTH
    factor = p["micro_inertia"] / p["length"] ** 2
    parts = [rf"$\ell=W/{1.0 / length:.0f}$", (r"$j=\ell^2$" if abs(factor - 1.0) < 1e-9
                                                  else rf"$j={factor:g}\,\ell^2$")]
    if abs(p["coupling_ratio"] - dipole.COUPLING_RATIO) > 1e-9:
        parts.append(rf"$\kappa/\mu={p['coupling_ratio']:g}$")
    return "micropolar\n" + ", ".join(parts)


def averaged(field: np.ndarray, resolution: int) -> np.ndarray:
    factor = int(round(FIGURE_SPACING * resolution / dipole.HALF_WIDTH))
    count = field.shape[0] // factor
    return field.reshape(count, factor, count, factor).mean(axis=(1, 3))


def quicklook(name: str, directory: pathlib.Path = FIGURES) -> pathlib.Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    sys.path.insert(0, str(FIGURES))
    import style
    style.setup()
    plt.rcParams["font.serif"] = ["CMU Serif", "Latin Modern Roman", "DejaVu Serif"]
    label = label_of(name)
    p = dipole.parameters(name)
    resolution = p["resolution"]
    control = CONTROLS[resolution]
    control_label = label_of(control)
    count = int(round(2.0 * dipole.HALF_WIDTH / FIGURE_SPACING))
    axis_nodes = -dipole.HALF_WIDTH + FIGURE_SPACING * (np.arange(count) + 0.5)
    keep = (axis_nodes > 0.0) & (axis_nodes <= HALF_HEIGHT)
    y = axis_nodes[keep]
    step = FIGURE_SPACING
    extent = [axis_nodes[0] - step / 2, axis_nodes[-1] + step / 2, -(y[-1] + step / 2), y[-1] + step / 2]
    norm = TwoSlopeNorm(vmin=-COLOUR_LIMIT, vcenter=0.0, vmax=COLOUR_LIMIT)
    columns = 3
    rows = len(FIGURE_TIMES) // columns
    width_mm = 150.0
    left_mm, right_mm, bar_mm = 15.0, 14.0, 3.0
    gap_x_mm, title_mm, gap_y_mm, bottom_mm, top_mm = 5.0, 4.5, 1.0, 10.0, 7.0
    panel_w = (width_mm - left_mm - right_mm - bar_mm - 3.0 - (columns - 1) * gap_x_mm) / columns
    panel_h = panel_w * (2.0 * HALF_HEIGHT) / 2.0
    height_mm = bottom_mm + rows * (panel_h + title_mm) + (rows - 1) * gap_y_mm + top_mm
    figure = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    image = None
    for index, moment in enumerate(FIGURE_TIMES):
        row, column = divmod(index, columns)
        x0 = left_mm + column * (panel_w + gap_x_mm)
        y0 = height_mm - top_mm - (row + 1) * (panel_h + title_mm) - row * gap_y_mm
        axis = figure.add_axes([x0 / width_mm, y0 / height_mm, panel_w / width_mm, panel_h / height_mm])
        upper = averaged(field_at(control, control_label, moment), resolution)[:, keep]
        lower = -averaged(field_at(name, label, moment), resolution)[:, keep][:, ::-1]
        image = axis.imshow(np.concatenate([lower, upper], axis=1).T, origin="lower", extent=extent, cmap="RdBu_r",
                            norm=norm, interpolation="nearest", rasterized=True)
        axis.axhline(0.0, color="0.55", linewidth=0.4)
        axis.set_xlim(extent[0], extent[1])
        axis.set_ylim(extent[2], extent[3])
        axis.set_aspect("equal")
        axis.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        axis.set_yticks([-0.5, 0.0, 0.5])
        axis.tick_params(labelbottom=row == rows - 1, labelleft=column == 0, length=2.0)
        if row == rows - 1:
            axis.set_xticklabels(["$-1$", "", "$0$", "", "$1$"])
            axis.set_xlabel(r"$x/W$")
        if column == 0:
            axis.set_ylabel(r"$y/W$")
        axis.set_title(rf"({'abcdefghijkl'[index]}) $tU/W={moment:g}$", fontsize=style.FONT_SIZE - 1.0, pad=2.5,
                       loc="left")
        if index == 0:
            axis.text(0.97, 0.94, "Newtonian", transform=axis.transAxes, ha="right", va="top",
                      fontsize=style.FONT_SIZE - 2.0)
            axis.text(0.97, 0.06, describe_run(name), transform=axis.transAxes, ha="right", va="bottom",
                      fontsize=style.FONT_SIZE - 2.0)
    figure.text(left_mm / width_mm, 1.0 - 2.0 / height_mm,
                f"upper halves: {control} (Newtonian, Re = 625); lower halves: {name}; W/dx = {resolution}",
                ha="left", va="top", fontsize=style.FONT_SIZE - 2.0)
    span = rows * (panel_h + title_mm) + (rows - 1) * gap_y_mm
    bar = figure.add_axes([(width_mm - right_mm - bar_mm) / width_mm, (bottom_mm + 0.125 * span) / height_mm,
                           bar_mm / width_mm, 0.75 * span / height_mm])
    colour_bar = figure.colorbar(image, cax=bar, extend="both")
    colour_bar.set_label(r"$\omega W/U$")
    colour_bar.set_ticks([-150, -100, -50, 0, 50, 100, 150])
    out = pathlib.Path(directory) / f"quicklook_visible_{name}.png"
    figure.savefig(out, dpi=300)
    plt.close(figure)
    return out


def command_quicklook(arguments) -> int:
    for name in arguments.names:
        print(f"[micropolar_dipole_visible] {quicklook(name, arguments.directory)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("table")
    look = commands.add_parser("quicklook")
    look.add_argument("names", nargs="+")
    look.add_argument("--directory", type=pathlib.Path, default=FIGURES)
    arguments = parser.parse_args()
    return {"table": command_table, "quicklook": command_quicklook}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
