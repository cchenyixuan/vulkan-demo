"""dam_neighbour_load.py LABEL=SERIES_DIR [...] --voxel 0.00888 --origin -0.00888 --dims 182 77 82 [--every 2]

The neighbour-loop load of a dumped state (step_<n>.npz of --dump-state-series): every particle's loop visits all
particles of the 27 voxels around its own (voxel edge = kernel support). Per dump: the mean number of loop
candidates of a fluid particle, the sum over the fluid particles, and the same for the wall particles that have
fluid in their 27 voxels (walls without fluid nearby do no neighbour work that matters here). Also the mean number
of true neighbours inside the support for a sample of fluid particles (--sample, 0 = skip).
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy import ndimage


def load_of_state(path: str, voxel: float, origin: float, dims: tuple, sample: int, generator) -> dict:
    with np.load(path) as stored:
        position = np.asarray(stored["position"], dtype=np.float64)
        fluid = np.asarray(stored["material"]) == 0
    index = np.floor((position - origin) / voxel).astype(np.int64)
    inside = np.all((index >= 0) & (index < np.asarray(dims)), axis=1)
    index = index[inside]
    fluid = fluid[inside]
    flat = (index[:, 0] * dims[1] + index[:, 1]) * dims[2] + index[:, 2]
    voxel_count = int(np.prod(dims))
    count_all = np.bincount(flat, minlength=voxel_count).reshape(dims).astype(np.float64)
    count_fluid = np.bincount(flat[fluid], minlength=voxel_count).reshape(dims).astype(np.float64)
    box = np.ones((3, 3, 3))
    candidates_all = ndimage.convolve(count_all, box, mode="constant", cval=0.0).ravel()
    candidates_fluid = ndimage.convolve(count_fluid, box, mode="constant", cval=0.0).ravel()
    fluid_candidates = candidates_all[flat[fluid]]
    wall_flat = flat[~fluid]
    wall_active = candidates_fluid[wall_flat] > 0.5
    wall_candidates = candidates_all[wall_flat[wall_active]]
    result = {
        "fluid": int(fluid.sum()), "outside_grid": int((~inside).sum()),
        "fluid_candidates_mean": float(fluid_candidates.mean()),
        "fluid_candidates_sum": float(fluid_candidates.sum()),
        "fluid_fluid_candidates_mean": float(candidates_fluid[flat[fluid]].mean()),
        "walls_with_fluid_nearby": int(wall_active.sum()),
        "wall_candidates_sum": float(wall_candidates.sum()),
        "voxels_with_fluid": int((count_fluid > 0.5).sum()),
        "fluid_per_occupied_voxel_p50": float(np.median(count_fluid[count_fluid > 0.5])),
    }
    if sample > 0:
        from scipy.spatial import cKDTree
        tree = cKDTree(position[inside])
        fluid_rows = np.flatnonzero(fluid)
        chosen = generator.choice(fluid_rows, size=min(sample, len(fluid_rows)), replace=False)
        lengths = tree.query_ball_point(position[inside][chosen], voxel, return_length=True, workers=8)
        result["fluid_neighbours_mean_sample"] = float(np.mean(lengths) - 1.0)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--voxel", type=float, required=True)
    parser.add_argument("--origin", type=float, required=True)
    parser.add_argument("--dims", type=int, nargs=3, required=True)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--json", default=None)
    arguments = parser.parse_args()
    generator = np.random.default_rng(1)
    everything = {}
    for run in arguments.runs:
        label, directory = run.split("=", 1)
        paths = sorted(glob.glob(os.path.join(directory, "step_*.npz")))[::arguments.every]
        everything[label] = {}
        for path in paths:
            step = int(os.path.basename(path).split("_")[1].split(".")[0])
            entry = load_of_state(path, arguments.voxel, arguments.origin, tuple(arguments.dims), arguments.sample,
                                  generator)
            everything[label][step] = entry
            print(f"{label} step {step}: fluid {entry['fluid']:,}, candidates per fluid particle "
                  f"{entry['fluid_candidates_mean']:.0f} (fluid only {entry['fluid_fluid_candidates_mean']:.0f}), "
                  f"sum {entry['fluid_candidates_sum']:.4e}, walls near fluid {entry['walls_with_fluid_nearby']:,} "
                  f"(sum {entry['wall_candidates_sum']:.4e}), voxels with fluid {entry['voxels_with_fluid']:,}"
                  + (f", true neighbours {entry['fluid_neighbours_mean_sample']:.1f}"
                     if "fluid_neighbours_mean_sample" in entry else ""), flush=True)
    if arguments.json:
        with open(arguments.json, "w") as handle:
            json.dump(everything, handle, indent=1)


if __name__ == "__main__":
    main()
