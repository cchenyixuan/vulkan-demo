"""reorder_interval_figure.py --out FILE.png - the growth of the step time after a defrag, for the dam break and
for the lid-driven cavity, against (left) the steps since the defrag and (right) the mean distance the fluid
particles have travelled since the defrag in kernel radii (claude/reorder_interval.md, section 3).

Every curve is the median step time by steps since the last defrag of one-card traced runs, divided by its value
just after the defrag (mean of the first three steps). The distance per step is the root-mean-square fluid speed
times the time step over the kernel radius h:
  cavity       from the developed state the runs start from (<case>/developed_velocity.npy);
  dam break    from the kinetic energy of a run with state output (probes.npz: mean of sqrt(2 E_k) over the time
               the traced run covers).
The curves are labelled at their ends; colours follow the entity (dam break blue and sky blue, cavity orange and
green)."""
import argparse
import pathlib
import sys

import numpy as np

REPOSITORY = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import defrag_cadence_summary  # noqa: E402

CURVES = (
    # label, run folders, colour, time step (s), kernel radius (m), source of the speed
    ("dam break, 10 mm", ["logs/v13/ablation/cadence/dambreak3d_spheric2_dx10mm_c500_card1"], "#0072B2",
     6.0 / 46508, 0.04, ("probes", "logs/v13/ablation/runs/F/SPH10_r1/probes.npz", 6.0)),
    ("dam break, 5 mm, first 2 s", ["logs/v13/ablation/cadence/dambreak3d_spheric2_dx5mm_c100_card0"], "#56B4E9",
     6.0 / 92894, 0.02, ("probes", "logs/v13/ablation/runs/F/SPH5_r1/probes.npz", 2.0)),
    ("cavity, 2-D, 8.2 M", [f"logs/v13/reorder/cavity/2d_developed_n1000_r{repeat}_k1_card{card}"
                            for repeat in (1, 2, 3) for card in (0, 1)], "#D55E00",
     0.15 * 0.0017605633802816902 / 100.0, 0.0017605633802816902,
     ("state", "cases/aligned/cavity2d_n2840/developed_velocity.npy")),
    ("cavity, 3-D, 8.0 M", [f"logs/v13/reorder/cavity/3d_developed_n1000_r{repeat}_k1_card{card}"
                            for repeat in (1, 2) for card in (0, 1)], "#009E73",
     0.15 * 0.020833333333333332 / 100.0, 0.020833333333333332,
     ("state", "cases/aligned/cavity3d_n192/developed_velocity.npy")),
)


def speed_of(source: tuple) -> float:
    if source[0] == "state":
        velocity = np.load(REPOSITORY / source[1]).astype(np.float64)
        return float(np.sqrt((velocity ** 2).sum(axis=1).mean()))
    with np.load(REPOSITORY / source[1]) as stored:
        time_values, energy, complete = stored["time"], stored["kinetic_energy"], stored["fluid_particles"] > 0
    inside = complete & (time_values <= source[2])
    return float(np.sqrt(2.0 * energy[inside]).mean())


def curve(folders: list) -> np.ndarray:
    by_age = np.nanmean(np.vstack([defrag_cadence_summary.summary(REPOSITORY / folder)["by_age"]
                                   for folder in folders if (REPOSITORY / folder / "trace").is_dir()]), axis=0)
    return by_age / float(np.mean(by_age[:3]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    for label, folders, colour, time_step, radius, source in CURVES:
        relative = curve(folders)
        age = np.arange(1, relative.shape[0] + 1)
        speed = speed_of(source)
        distance = age * speed * time_step / radius
        excess = 100.0 * (relative - 1.0)
        smooth = np.convolve(excess, np.ones(5) / 5.0, mode="same")
        smooth[:2], smooth[-2:] = excess[:2], excess[-2:]
        print(f"{label}: rms speed {speed:.3f} m/s, {speed * time_step / radius:.5f} h per step; growth after 10 / 100 "
              f"/ last step: {excess[9]:.1f} / {excess[min(99, excess.size - 1)]:.1f} / {smooth[-3]:.1f} %")
        for axis, x in ((axes[0], age), (axes[1], distance)):
            axis.plot(x, smooth, color=colour, linewidth=2.0, label=label)
            if axis is axes[1]:             # the left panel has the legend; the ends of its curves crowd each other
                axis.annotate(label, (x[-3], smooth[-3]), xytext=(4, 0), textcoords="offset points", color="#333333",
                              fontsize=8, va="center")
    axes[0].set_xlabel("steps since the last defrag")
    axes[1].set_xlabel("mean distance travelled by the fluid since the last defrag (kernel radii)")
    for axis in axes:
        axis.set_xscale("log")
        axis.set_ylabel("step time above the step just after a defrag (%)")
        axis.grid(True, color="#DDDDDD", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.margins(x=0.18)
    axes[0].legend(frameon=False, loc="upper left")
    figure.savefig(arguments.out, dpi=170)
    print(arguments.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
