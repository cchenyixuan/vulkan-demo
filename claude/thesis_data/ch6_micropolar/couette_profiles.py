"""
Concentric cylinders on wall_boundary crossing: the binned profiles of every run at kappa / mu = 3, kept as
data/couette_profiles_kappa3.json (no figure). The thesis redoes each run's fit of the torque from this file.

Runs (experiment/wall_crossing/micropolar_couette.py, logs/micropolar_mechanism/couette/<run>/summary.json): the
matrix m_l = g / (2 l) in (1, 2, 5, 10) x g / dx in (50, 100, 200) with w_b = 0 on both walls (twelve runs), the run
with w_b = the cylinder's angular velocity (n100_l10_follow) and the three Newtonian controls. Not here: the runs
at kappa / mu = 1 and 0.5, the family w_b = s A, the runs with another epsilon factor, the stopped cylinder.

The file: run -> the keys of data/fig_01_couette_profiles.json (parameters, particles, time, radius, velocity, spin,
count, torque_fit_deviation) and edges. One radial bin per particle spacing between the cylinders (edges, metres);
radius, velocity (v_theta) and spin (w) are the means over the particles of a bin and over the samples of the last
tenth of the run, count the number of particles summed over those samples.

Run from the repository root:  python claude/thesis_data/ch6_micropolar/couette_profiles.py
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from experiment.wall_crossing import micropolar_couette as couette                            # noqa: E402

EXPORT = HERE / "data" / "couette_profiles_kappa3.json"
COUPLING_RATIO = 3.0


def chosen_runs() -> list:
    """The runs of the tool at kappa / mu = 3 with the tool's epsilon factor: w_b = 0, follow, the controls."""
    runs = []
    for name, entry in couette.RUNS.items():
        if name.endswith(couette.STOPPED_SUFFIX) or len(entry) > 4 or isinstance(entry[3], tuple):
            continue
        if couette.COUPLING_RATIO_OF.get(name, couette.COUPLING_RATIO) != COUPLING_RATIO:
            continue
        runs.append(name)
    return runs


def main() -> int:
    data, missing = {}, []
    for run in chosen_runs():
        path = couette.OUT_ROOT / run / "summary.json"
        if not path.exists():
            missing.append(run)
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        profile = summary["profile"]
        data[run] = {"parameters": summary["parameters"], "particles": summary["particles"], "time": summary["time"],
                     "radius": profile["radius"], "velocity": profile["velocity"], "spin": profile["spin"],
                     "count": profile["count"], "torque_fit_deviation": summary["torque_fit_deviation"],
                     "edges": profile["edges"]}
    EXPORT.parent.mkdir(exist_ok=True)
    EXPORT.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    kinds = [entry["parameters"]["kind"] + ":" + entry["parameters"]["micro_rotation"] for entry in data.values()]
    print(f"{EXPORT.relative_to(HERE.parents[2])}: {len(data)} runs ({kinds.count('micropolar:zero')} with w_b = 0, "
          f"{kinds.count('micropolar:follow')} follow, {kinds.count('newtonian:zero')} controls)")
    for run, entry in data.items():
        print(f"  {run}: {len(entry['radius'])} bins, {entry['particles']} particles, torque from the profile fit "
              f"{100.0 * entry['torque_fit_deviation']:+.3f} % of exact")
    if missing:
        print("no summary yet: " + ", ".join(missing))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
