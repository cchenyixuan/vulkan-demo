"""
quicklook.py - quick-look figures and the data of thesis chapter 7, case B (Taylor-Couette flow with end plates;
experiment/app_cases/taylor_couette_cells.py, claude/app_cases_report.md). The thesis figures are drawn elsewhere
from data/.

    fig_b1_onset          (a) A^2 against Re (A = the largest |u_r| of the azimuthal mean at mid-gap within |z| < 3 d,
                          after its mean over the height is taken off), with the straight line through the runs above
                          the onset and its zero Re_c; (b) the torque on the inner cylinder over the laminar Couette
                          torque T_C = 64 pi mu, whole height and the middle section |z| < 3 d; the dashed lines
                          are the micropolar groups' laminar torques (infinite cylinders, closed form)
    fig_b2_stream_function   the Stokes stream function in the meridional plane at Re = 100 (z horizontal)

    data/taylor_couette.json   the table claude/app_cases/taylor_couette.json (copy)
    data/<run>_block.npz       radial_edges, axial_edges, stream_function, radial_velocity, azimuthal_velocity,
                               axial_velocity (the last block's means)
    data/<run>_series.json     time (d^2 / nu), amplitude, mid_gap_mean, torque_inner, torque_inner_middle, energy

Run from the repository root:  python claude/thesis_data/ch7_taylor_couette/quicklook.py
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

from experiment.app_cases import common, taylor_couette_cells as tool                        # noqa: E402

DATA = HERE / "data"
TABLE = common.TABLES / "taylor_couette.json"
STREAM_RUN = "re100_n20"


def save(figure, stem: str) -> None:
    for suffix in ("pdf", "png"):
        figure.savefig(HERE / f"{stem}.{suffix}", dpi=style.RASTER_DPI)
    plt.close(figure)
    print(f"[ch7_taylor_couette] {stem}.pdf, .png")


def export() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    if (common.LOGS / tool.TOOL).exists():
        tool.command_table(None)
        shutil.copyfile(TABLE, DATA / "taylor_couette.json")
        table = json.loads(TABLE.read_text(encoding="utf-8"))
        for name in table["runs"]:
            directory = common.LOGS / tool.TOOL / name
            block = common.last_block(directory)
            np.savez_compressed(DATA / f"{name}_block.npz",
                                **{key: block[key].astype(np.float32) for key in
                                   ("radial_edges", "axial_edges", "stream_function", "radial_velocity",
                                    "azimuthal_velocity", "axial_velocity")})
            rows = common.read_series(directory)
            keys = ("time_units", "amplitude", "mid_gap_mean", "torque_inner", "torque_inner_middle", "energy",
                    "density_error_mean")
            (DATA / f"{name}_series.json").write_text(
                json.dumps({key: [row[key] for row in rows] for key in keys}), encoding="utf-8", newline="\n")
    return json.loads((DATA / "taylor_couette.json").read_text(encoding="utf-8"))


def group_of(row: dict) -> str:
    p = row["parameters"]
    return (f"n{p['resolution']}" + ("" if p["gap_over_length"] is None else f"_m{p['gap_over_length']}")
            + ("_follow" if p["inner_rotation"] == "follow" else ""))


LABELS = {"n20": r"Newtonian, $d/\Delta x = 20$", "n40": r"Newtonian, $d/\Delta x = 40$",
          "n20_m2": r"micropolar, $d/\ell = 2$", "n20_m4": r"micropolar, $d/\ell = 4$",
          "n20_m2_follow": r"micropolar, $d/\ell = 2$, follow"}


def main() -> None:
    style.setup()
    table = export()
    runs = table["runs"]
    groups = {}
    for row in runs.values():
        groups.setdefault(group_of(row), []).append(row)
    figure, (onset_axis, torque_axis) = plt.subplots(1, 2, figsize=(style.WIDE, 0.42 * style.WIDE))
    for index, (key, rows) in enumerate(sorted(groups.items())):
        rows = sorted(rows, key=lambda row: row["parameters"]["reynolds"])
        reynolds = np.array([row["parameters"]["reynolds"] for row in rows], dtype=float)
        colour, marker = style.SERIES[index % len(style.SERIES)]
        filled = [row["end_reason"] == "converged" for row in rows]
        for axis, values, fill in ((onset_axis, [row["amplitude"] ** 2 for row in rows], "full"),
                                   (torque_axis, [row["torque_inner_over_couette"] for row in rows], "full"),
                                   (torque_axis, [row["torque_middle_over_couette"] for row in rows], "none")):
            axis.plot(reynolds, values, linestyle="none", marker=marker, markersize=style.MARKER_SIZE, color=colour,
                      fillstyle=fill, label=LABELS.get(key, key) if (axis is onset_axis) else None)
        # the laminar torque of the group between infinite cylinders (1 for the Newtonian fluid, drawn once below)
        laminar = rows[0].get("laminar_torque_over_couette", 1.0)
        if laminar != 1.0:
            torque_axis.plot(reynolds[[0, -1]] + np.array([-2.0, 2.0]), [laminar, laminar], color=colour,
                             linewidth=0.6, linestyle=(0, (2, 2)))
        onset = table["onsets"].get(key, {})
        if onset.get("critical_reynolds"):
            line = np.array([onset["critical_reynolds"], max(onset["fitted_reynolds"])])
            onset_axis.plot(line, onset["slope"] * (line - onset["critical_reynolds"]), color=colour, linewidth=0.8)
    onset_axis.axvline(table["critical_reynolds_linear_theory"], color=style.INK, linewidth=0.7,
                       linestyle=(0, (4, 2)))
    onset_axis.set_xlabel("Re")
    onset_axis.set_ylabel(style.math(r"A^2\,/\,(\Omega_i R_i)^2"))
    onset_axis.legend(frameon=False, fontsize=style.FONT_SIZE - 2.0)
    torque_axis.axhline(1.0, color=style.GRID, linewidth=0.6, zorder=0)
    torque_axis.set_xlabel("Re")
    torque_axis.set_ylabel(style.math(r"T\,/\,T_C") + " (filled: whole height; open: middle)")
    for axis, letter in ((onset_axis, "a"), (torque_axis, "b")):
        style.panel_letter(axis, letter)
    figure.tight_layout()
    save(figure, "fig_b1_onset")

    if (DATA / f"{STREAM_RUN}_block.npz").exists():
        with np.load(DATA / f"{STREAM_RUN}_block.npz") as archive:
            block = {key: archive[key] for key in archive.files}
        stream = block["stream_function"].astype(np.float64)
        centres = 0.5 * (block["axial_edges"][1:] + block["axial_edges"][:-1])
        largest = np.abs(stream).max()
        levels = largest * np.array([-0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9])
        figure, axis = plt.subplots(figsize=(style.WIDE, 0.2 * style.WIDE))
        axis.contour(centres, block["radial_edges"], stream, levels=levels, colors=style.INK, linewidths=0.6,
                     linestyles=["dashed" if level < 0.0 else "solid" for level in levels])
        axis.set_aspect("equal")
        axis.set_xlabel(style.math(r"z\,/\,d"))
        axis.set_ylabel(style.math(r"r\,/\,d"))
        axis.set_yticks((1.0, 1.5, 2.0))
        figure.tight_layout()
        save(figure, "fig_b2_stream_function")


if __name__ == "__main__":
    main()
