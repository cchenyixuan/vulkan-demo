"""
quicklook.py - quick-look figures and the data of thesis chapter 7, case A (vortex breakdown in a cylinder with a
rotating lid; experiment/app_cases/rotating_lid.py, claude/app_cases_report.md). The thesis figures are drawn
elsewhere from data/.

    fig_a1_axis_velocity     v_z(0, z) of every Newtonian run at Re = 1854 (mean of the last 50 / Omega), the
                             reference stagnation points as ticks
    fig_a2_stream_function   the Stokes stream function psi(r, z) of the runs that exist (one panel each): the main
                             cell in grey, the bubbles (reversed psi) in colour
    fig_a3_stagnation        the stagnation points against R / dx, the references as horizontal lines

    data/rotating_lid.json   the table claude/app_cases/rotating_lid.json (copy)
    data/<run>_block.npz     of every run: axis_heights, axis_velocity, radial_edges, axial_edges, stream_function,
                             azimuthal_velocity, radial_velocity, axial_velocity (the last block's means)
    data/<run>_series.json   time, energy, angular momentum, the three torques, max |v| (every 1 / Omega)

Heights z are measured from the rotating lid (z = 0); the references are distances from the stationary lid (z = H),
which is the assumption drawn here (to be confirmed against the papers).

Run from the repository root:  python claude/thesis_data/ch7_rotating_lid/quicklook.py
"""
import importlib.util
import json
import pathlib
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
specification = importlib.util.spec_from_file_location("style", HERE.parent / "ch6_micropolar" / "style.py")
style = importlib.util.module_from_spec(specification)
specification.loader.exec_module(style)

from experiment.app_cases import common, rotating_lid as tool                                # noqa: E402

DATA = HERE / "data"
TABLE = common.TABLES / "rotating_lid.json"
REFERENCE = "Mittal, Dutta & Fischer 2019"


def save(figure, stem: str) -> None:
    for suffix in ("pdf", "png"):
        figure.savefig(HERE / f"{stem}.{suffix}", dpi=style.RASTER_DPI)
    plt.close(figure)
    print(f"[ch7_rotating_lid] {stem}.pdf, .png")


def export() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    if (common.LOGS / tool.TOOL).exists():
        tool.command_table(None)
        shutil.copyfile(TABLE, DATA / "rotating_lid.json")
        for directory in sorted((common.LOGS / tool.TOOL).glob("*")):
            if directory.name.startswith("smoke") or directory.name.endswith("_timing"):
                continue
            block = common.last_block(directory)
            if block is None:
                continue
            np.savez_compressed(DATA / f"{directory.name}_block.npz",
                                **{key: block[key].astype(np.float32) for key in
                                   ("axis_heights", "axis_velocity", "radial_edges", "axial_edges", "stream_function",
                                    "azimuthal_velocity", "radial_velocity", "axial_velocity")})
            rows = common.read_series(directory)
            keys = ("time_units", "energy", "angular_momentum", "torque_lid", "torque_side", "torque_top",
                    "speed_maximum", "density_error_mean")
            (DATA / f"{directory.name}_series.json").write_text(
                json.dumps({key: [row[key] for row in rows] for key in keys}), encoding="utf-8", newline="\n")
    return json.loads((DATA / "rotating_lid.json").read_text(encoding="utf-8"))


def block_of(name: str) -> dict:
    with np.load(DATA / f"{name}_block.npz") as archive:
        return {key: archive[key] for key in archive.files}


def main() -> None:
    style.setup()
    table = export()
    runs = {name: row for name, row in table["runs"].items() if "stagnation_points_from_rotating_lid" in row}
    height = table["height"]
    references = table["references"]
    newtonian = {name: row for name, row in runs.items() if row["parameters"]["kind"] == "newtonian"
                 and row["parameters"]["reynolds"] == 1854}
    ordered = sorted(newtonian, key=lambda name: runs[name]["parameters"]["resolution"])

    # ---- a1: v_z on the axis
    figure, axis = plt.subplots(figsize=(style.WIDE, 0.5 * style.WIDE))
    for index, name in enumerate(ordered):
        block = block_of(name)
        colour = style.SERIES[index % len(style.SERIES)][0]
        axis.plot(block["axis_heights"], block["axis_velocity"], color=colour, linewidth=1.1,
                  label=rf"$R/\Delta x = {runs[name]['parameters']['resolution']}$"
                  + ("" if runs[name]["end_reason"] == "converged" else " (not converged)"))
    axis.axhline(0.0, color=style.GRID, linewidth=0.6, zorder=0)
    for point in references[REFERENCE]:
        axis.axvline(height - point, color=style.INK, linewidth=0.6, linestyle=(0, (1, 2)), zorder=0)
    axis.set_xlim(0.0, height)
    axis.set_ylim(-0.02, 0.012)
    axis.set_xlabel(style.math(r"z\,/\,R") + " (from the rotating lid)")
    axis.set_ylabel(style.math(r"v_z(0, z)\,/\,(\Omega R)"))
    axis.legend(frameon=False, fontsize=style.FONT_SIZE - 1.5)
    figure.tight_layout()
    save(figure, "fig_a1_axis_velocity")

    # ---- a2: psi
    names = sorted(runs, key=lambda name: (runs[name]["parameters"]["kind"] != "newtonian",
                                           runs[name]["parameters"]["reynolds"],
                                           runs[name]["parameters"]["resolution"], name))
    columns = max(1, min(5, len(names)))
    rows = -(-len(names) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(min(style.WIDE, 1.3 * columns + 0.6), 3.3 * rows),
                                squeeze=False)
    for axis in axes.flat[len(names):]:
        axis.set_visible(False)
    for axis, name in zip(axes.flat, names):
        block = block_of(name)
        stream = block["stream_function"].astype(np.float64)
        centres = 0.5 * (block["axial_edges"][1:] + block["axial_edges"][:-1])
        lowest = stream.min()
        axis.contour(block["radial_edges"], centres, stream.T, levels=np.linspace(lowest, 0.0, 13)[1:-1],
                     colors=style.MUTED, linewidths=0.5, linestyles="solid")
        positive = stream.max()
        if positive > 0.0:
            axis.contour(block["radial_edges"], centres, stream.T, levels=positive * np.array([0.02, 0.2, 0.6]),
                         colors=style.SERIES[1][0], linewidths=0.8, linestyles="solid")
        axis.contour(block["radial_edges"], centres, stream.T, levels=[0.0], colors=style.INK, linewidths=0.8)
        axis.set_aspect("equal")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, height)
        axis.set_xticks((0.0, 1.0))
        axis.set_xlabel(style.math(r"r\,/\,R"))
        p = runs[name]["parameters"]
        variant = "" if p["kind"] == "newtonian" else ("\nmp, lid follow" if p["lid_rotation"] == "follow"
                                                         else "\nmp, lid no-spin")
        axis.set_title(f"Re {p['reynolds']}, R/dx {p['resolution']}" + variant,
                       fontsize=style.FONT_SIZE - 2.0, pad=3.0)
    for row_axes in axes:
        row_axes[0].set_ylabel(style.math(r"z\,/\,R"))
    figure.tight_layout()
    save(figure, "fig_a2_stream_function")

    # ---- a3: the stagnation points against the resolution
    figure, axis = plt.subplots(figsize=(style.NARROW * 1.3, style.NARROW))
    for index, point in enumerate(references[REFERENCE]):
        axis.axhline(point, color=style.INK, linewidth=0.7, linestyle=(0, (4, 2)),
                     label=REFERENCE if index == 0 else None)
    for index, point in enumerate(references["Escudier 1984 (experiment)"]):
        axis.axhline(point, color=style.MUTED, linewidth=0.7, linestyle=(0, (1, 1.5)),
                     label="Escudier 1984" if index == 0 else None)
    for name in ordered:
        points = runs[name]["stagnation_points_from_stationary_lid"]
        resolution = runs[name]["parameters"]["resolution"]
        axis.plot([resolution] * len(points), points, linestyle="none", marker="o", markersize=style.MARKER_SIZE,
                  color=style.SERIES[0][0], fillstyle="full" if runs[name]["end_reason"] == "converged" else "none")
    axis.set_xlabel(style.math(r"R\,/\,\Delta x"))
    axis.set_ylabel("stagnation points, distance from the stationary lid / R")
    axis.set_xlim(40, 136)
    axis.set_ylim(0.3, 1.4)
    axis.legend(frameon=False, fontsize=style.FONT_SIZE - 2.0)
    figure.tight_layout()
    save(figure, "fig_a3_stagnation")


if __name__ == "__main__":
    main()
