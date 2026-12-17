"""
Figure 16 - the micropolar terms used as a "vorticity store" (Bender et al., IEEE TVCG 25 (2019) 2284): coefficients
outside the admissible range (c > 2 nu, the viscosity of the Newtonian limit nu - c / 2 is zero or negative), xi = 0,
w(0) = 0, on the coarse dipole run (W / dx = 250) against the Newtonian run at W / dx = 1000 (the sensitivity round,
part B). nu = (mu + kappa) / rho is the viscosity of the Newtonian run, c = kappa / rho, tau = j / (2 c).

  (a) the enstrophy Z(t): the reference (W / dx = 1000, black), the Newtonian run at W / dx = 250 (grey, dashed) and
      the runs of RUNS (1, 2, 3)
  (b) the palinstrophy over the enstrophy P / Z (a measure of the vorticity's small scales), same lines
  (c) the energy account to t = W / U, per run: the drop E(0) - E(1) = viscous loss - input + numerical dissipation,
      with the viscous loss nu int sum V |omega|^2 dt (what the Newtonian fluid of viscosity nu loses on the same
      vorticity), the input of the micro-rotation terms (= viscous loss - int (Phi_N + Phi_r) dt, drawn downwards)
      and the numerical dissipation (the rest)
  (d) the vorticity at t U / W = 0.35 and 0.65 on [0.5 W, W] x [0, 0.5 W] (the upper half; the flow is symmetric):
      the reference, the Newtonian run at W / dx = 250, the run BEST (the closest to the reference) and the run
      STRONG (Bender's numbers with the viscosity kept)

Runs: experiment/wall_crossing/micropolar_dipole.py; table claude/micropolar_crossing/dipole_role2.json
(micropolar_dipole_sensitivity.py role2). What the figure draws is kept as data/fig_16_dipole_role2.json (lines and
bars) and data/fig_16_dipole_role2_fields.npz (the eight fields).

Run from the repository root:  python claude/thesis_data/ch6_micropolar/fig_16_dipole_role2.py
With --wall free: the same figure of the repeats on the free wall of the micro-rotation (the runs of 2026-12-12 had
w_b = 0 in c curl w): table dipole_role2_free.json, outputs fig_16_dipole_role2_free.*, data files of the same format.
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

import style
from experiment.wall_crossing import micropolar_dipole as dipole

STEM = "fig_16_dipole_role2"
EXPORT = style.HERE / "data" / f"{STEM}.json"
FIELDS = style.HERE / "data" / f"{STEM}_fields.npz"
TABLE = "claude/micropolar_crossing/dipole_role2.json"
FREE = False
REFERENCE, COARSE = "control_n1000", "control_n250"
RUNS = ["role2_c2_tau10_n250", "role2_c5_tau10_n250", "bender_c005_nu_n250"]
BEST, STRONG = "role2_c2_tau10_n250", "bender_c005_nu_n250"
LABELS = {REFERENCE: r"Newtonian, $W/\Delta x = 1000$", COARSE: r"Newtonian, $W/\Delta x = 250$",
          "role2_c2_tau10_n250": r"1: $c = 2\nu,\ \tau = 10\,W/U$", "role2_c5_tau10_n250": r"2: $c = 5\nu,\ \tau = 10\,W/U$",
          "bender_c005_nu_n250": r"3: $c = 0.05\,UW,\ j = 2\,W^{2}$"}
COLUMNS = ((REFERENCE, "Newtonian, 1000"), (COARSE, "Newtonian, 250"), (BEST, "1 (the closest)"),
           (STRONG, "3 (Bender's numbers)"))
MOMENTS = (0.35, 0.65)
WINDOW = ((0.5, 1.0), (0.0, 0.5))           # x and y of the fields shown
LEVEL = 200.0                               # the colour scale of the fields: -LEVEL .. LEVEL (U / W)
KEYS = ("time", "enstrophy", "palinstrophy", "energy", "kinetic_energy", "spin_energy")
ACCOUNT = ("until", "energy_drop", "viscous_loss", "micropolar_input", "numerical_dissipation",
           "dissipation_newtonian", "dissipation_rotation", "dissipation_gradient", "exchange_wall",
           "exchange_interior")


def select_wall(wall: str) -> None:
    """--wall free: the repeats of the runs of part B on the free wall of the micro-rotation. The table is
    dipole_role2_free.json, a run of part B is read from <run>_free_n<N>, the outputs are <stem>_free; the keys of
    the data files stay the names of the runs of 2026-12-12 (the format of the original files), "labels" names
    the runs they hold."""
    global STEM, EXPORT, FIELDS, TABLE, FREE
    FREE = wall == "free"
    if FREE:
        STEM = f"{STEM}_free"
        EXPORT = style.HERE / "data" / f"{STEM}.json"
        FIELDS = style.HERE / "data" / f"{STEM}_fields.npz"
        TABLE = "claude/micropolar_crossing/dipole_role2_free.json"


def label_of(run: str) -> str:
    """The label of the run a key stands for."""
    return dipole.role_two_free_name(run) if FREE and run in dipole.ROLE_TWO_RUNS else run


def field_of(run: str, moment: float) -> np.ndarray:
    directory = dipole.run_directory(label_of(run))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    step = int(round(moment / summary["timestep"]))
    with np.load(directory / "fields" / f"field_{step:08d}.npz") as archive:
        field = archive["vorticity"].astype(np.float32)
    count = field.shape[0]
    axis = -1.0 + (np.arange(count) + 0.5) * 2.0 / count
    columns = (axis >= WINDOW[0][0]) & (axis <= WINDOW[0][1])
    rows = (axis >= WINDOW[1][0]) & (axis <= WINDOW[1][1])
    return field[np.ix_(columns, rows)]


def export() -> tuple:
    names = [REFERENCE, COARSE] + RUNS
    if all((dipole.run_directory(label_of(run)) / "samples.npz").exists() for run in names) and style.exists(TABLE):
        table = style.load_json(TABLE)["runs"]
        data = {"runs": names, "best": BEST, "strong": STRONG, "series": {}, "account": {}, "diverged": {}}
        if FREE:
            data.update(wall_micro_rotation="free", labels={run: label_of(run) for run in names})
        for run in names:
            samples = np.load(dipole.run_directory(label_of(run)) / "samples.npz")
            data["series"][run] = {key: [float(value) for value in samples[key]] for key in KEYS}
            account = table[run]["account"]["to_end"]
            data["account"][run] = {key: account[key] for key in ACCOUNT}
            data["diverged"][run] = table[run].get("diverged")
        EXPORT.parent.mkdir(exist_ok=True)
        EXPORT.write_text(json.dumps(data), encoding="utf-8", newline="\n")
        fields = {}
        for run, _ in COLUMNS:
            for moment in MOMENTS:
                fields[f"{run}_t{moment:.2f}"] = field_of(run, moment).astype(np.float16)
        np.savez_compressed(FIELDS, window=np.array(WINDOW), **fields)
    return json.loads(EXPORT.read_text(encoding="utf-8")), dict(np.load(FIELDS))


def main() -> None:
    style.setup()
    data, fields = export()
    names = data["runs"]
    looks = {REFERENCE: {"color": style.INK, "linewidth": 1.1, "linestyle": "-"},
             COARSE: {"color": style.MUTED, "linewidth": 1.0, "linestyle": (0, (4, 2))}}
    for index, run in enumerate(names[2:]):
        looks[run] = {"color": style.SERIES[index][0], "linewidth": 1.1, "linestyle": "-"}
    aspect = 0.9                                     # the figure's height over its width
    figure = plt.figure(figsize=(style.WIDE, aspect * style.WIDE))
    top, height = 0.715, 0.25
    enstrophy_axis = figure.add_axes((0.085, top, 0.235, height))
    ratio_axis = figure.add_axes((0.415, top, 0.235, height))
    account_axis = figure.add_axes((0.745, top, 0.24, height))
    for run in names:
        entry = data["series"][run]
        times = np.asarray(entry["time"])
        enstrophy_axis.plot(times, entry["enstrophy"], label=LABELS[run], **looks[run])
        ratio_axis.plot(times, np.asarray(entry["palinstrophy"]) / np.asarray(entry["enstrophy"]), **looks[run])
    enstrophy_axis.set_xlim(0.2, 1.0)
    enstrophy_axis.set_ylim(100.0, 1050.0)
    enstrophy_axis.set_xlabel(style.math(r"t\,U\,/\,W"))
    enstrophy_axis.set_ylabel(style.math(rf"{style.ENSTROPHY}\,/\,U^{{2}}"))
    ratio_axis.set_xlim(0.0, 1.0)
    ratio_axis.set_yscale("log")
    ratio_axis.set_xlabel(style.math(r"t\,U\,/\,W"))
    ratio_axis.set_ylabel(style.math(rf"P\,W^{{2}}\,/\,{style.ENSTROPHY}"))
    figure.legend(*enstrophy_axis.get_legend_handles_labels(), loc="center", bbox_to_anchor=(0.5, 0.618), ncol=3,
                  fontsize=style.FONT_SIZE - 1.5, handlelength=2.0, columnspacing=1.6, handletextpad=0.5,
                  labelspacing=0.3)
    # (c) the account: one group of four bars per run that has the terms (not the reference); the input is drawn
    # downwards: drop = viscous loss - input + numerical dissipation
    parts = (("energy_drop", r"$E(0) - E(1)$", style.INK, 1.0), ("viscous_loss", "viscous loss", style.SERIES[0][0], 1.0),
             ("micropolar_input", r"$-$input", style.SERIES[1][0], -1.0),
             ("numerical_dissipation", "numerical", style.SERIES[4][0], 1.0))
    shown = names[1:]
    width = 0.2
    for part_index, (key, label, colour, sign) in enumerate(parts):
        account_axis.bar(np.arange(len(shown)) + (part_index - 1.5) * width,
                         [sign * data["account"][run][key] for run in shown], width=width * 0.9, color=colour,
                         label=label)
    account_axis.axhline(0.0, color=style.INK, linewidth=0.5)
    account_axis.set_xticks(np.arange(len(shown)))
    account_axis.set_xticklabels(["N 250"] + [f"{index + 1}" for index in range(len(shown) - 1)])
    account_axis.tick_params(axis="x", length=0)
    account_axis.set_ylim(-1.15, 2.45)
    account_axis.set_ylabel(style.math(r"\mathrm{energy}\,/\,(U^{2} W^{2})"))
    account_axis.legend(loc="upper left", fontsize=style.FONT_SIZE - 2.5, handlelength=0.9, handletextpad=0.4,
                        labelspacing=0.2, borderaxespad=0.3, ncol=2, columnspacing=0.7)
    # (d) the fields: square panels
    side, gap = 0.186, 0.016
    extent = (WINDOW[0][0], WINDOW[0][1], WINDOW[1][0], WINDOW[1][1])
    bottoms = (0.075 + side / aspect + 0.02, 0.075)
    image = None
    for row, moment in enumerate(MOMENTS):
        for column, (run, title) in enumerate(COLUMNS):
            axis = figure.add_axes((0.085 + column * (side + gap), bottoms[row], side, side / aspect))
            image = axis.imshow(fields[f"{run}_t{moment:.2f}"].astype(np.float32).T, origin="lower", extent=extent,
                                cmap=style.FIELD_SIGNED, vmin=-LEVEL, vmax=LEVEL, interpolation="bilinear")
            axis.set_xticks((0.6, 0.8, 1.0))
            axis.set_yticks((0.0, 0.2, 0.4))
            axis.set_xticklabels(["0.6", "0.8", "1"] if row == len(MOMENTS) - 1 else [])
            axis.set_yticklabels(["0", "0.2", "0.4"] if column == 0 else [])
            if column == 0:
                axis.set_ylabel(style.math(r"y\,/\,W"))
            if row == len(MOMENTS) - 1:
                axis.set_xlabel(style.math(r"x\,/\,W"))
            if row == 0:
                axis.set_title(title, fontsize=style.FONT_SIZE - 1.8, pad=3.0)
            axis.text(0.04, 0.95, rf"$t\,U/W = {moment:g}$", transform=axis.transAxes, va="top",
                      fontsize=style.FONT_SIZE - 2.0)
            if row == 0 and column == 0:
                style.panel_letter(axis, "d", y=1.1)
    for axis, letter in zip((enstrophy_axis, ratio_axis, account_axis), "abc"):
        style.panel_letter(axis, letter)
    bar_axis = figure.add_axes((0.085 + 4 * (side + gap), bottoms[1], 0.012, bottoms[0] + side / aspect - bottoms[1]))
    bar = figure.colorbar(image, cax=bar_axis)
    bar.set_label(style.math(r"\omega\,W\,/\,U"))
    style.save(figure, STEM)
    for run in shown:
        account = data["account"][run]
        print(f"  {run:>22}: E drop {account['energy_drop']:+.4f}, viscous loss {account['viscous_loss']:+.4f}, input "
              f"{account['micropolar_input']:+.4f}, numerical {account['numerical_dissipation']:+.4f}"
              + (f", DIVERGED at {data['diverged'][run]['time']:.4f}" if data["diverged"][run] else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wall", choices=("body", "free"), default="body",
                        help="free: the repeats on the free wall of the micro-rotation -> <stem>_free")
    select_wall(parser.parse_args().wall)
    main()
