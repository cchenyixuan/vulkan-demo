"""
state_dump_v13.py - tag every particle with its row in the global case and dump the end state sorted by that id,
so that two runs of one case can be compared particle by particle (V13 dynamic load balancing checks).

The id rides in extension_fields (z = id // 2**20, w = id % 2**20), as in experiment/seam_audit: no kernel reads
it, defrag and the balancer's block transfer move it with the particle, and a particle crossing the cut keeps it
only with V13_TRANSPORT_EXTENSION=1 (set it for every run of a comparison).

    from experiment.v13.analysis import state_dump_v13
    state_dump_v13.install(SphSimulatorV13)                     # before the simulators are built
    state_dump_v13.assign(sims, global_case, chain.cuts[0])     # before bootstrap (two slabs; one: cut = None)
    ...
    state_dump_v13.dump(sims, global_case, "run.npz")

    python -m experiment.v13.analysis.state_dump_v13 A.npz B.npz [C.npz ...]   # every later dump against A
"""
from __future__ import annotations

import sys

import numpy as np

ID_BASE = 2 ** 20
ATTRIBUTE = "_state_dump_global_ids"
FIELDS = ("position_voxel_id", "velocity_mass", "density_pressure", "extension_fields")


def slab_global_ids(global_case, cut) -> list[np.ndarray]:
    """Rows of the global case owned by each slab, in upload order (the partition's column test and clamp)."""
    count = global_case.initial.positions.shape[0]
    if cut is None:
        return [np.arange(count, dtype=np.int64)]
    grid_nx = global_case.grid.grid_dimension_x
    columns = np.floor((global_case.initial.positions[:, 0] - global_case.grid.origin_x)
                       / global_case.physics.smoothing_length).astype(np.int64)
    np.clip(columns, 0, grid_nx - 1, out=columns)
    # one cut (an int, two slabs) or the chain's list of cuts (N slabs)
    boundaries = [0] + ([int(cut)] if np.isscalar(cut) else [int(value) for value in cut]) + [grid_nx]
    return [np.flatnonzero((columns >= first) & (columns < last))
            for first, last in zip(boundaries[:-1], boundaries[1:])]


def install(simulator_class) -> None:
    """Wrap _build_initial_data once: a simulator carrying ids (assign) uploads them in extension_fields."""
    if getattr(simulator_class._build_initial_data, "_state_dump", False):
        return
    original = simulator_class._build_initial_data

    def build_initial_data_with_ids(self):
        data = original(self)
        ids = getattr(self, ATTRIBUTE, None)
        if ids is None:
            return data
        if "extension_fields" in data:
            raise RuntimeError("the solver uploads extension_fields itself")
        if ids.size != self.case.initial.positions.shape[0]:
            raise RuntimeError(f"{ids.size} ids for {self.case.initial.positions.shape[0]} initial particles")
        fields = np.zeros((self.case.capacities.total_pool_capacity(), 4), dtype=np.float32)
        first = self.own_first_pid()
        fields[first:first + ids.size, 2] = (ids // ID_BASE).astype(np.float32)
        fields[first:first + ids.size, 3] = (ids % ID_BASE).astype(np.float32)
        data["extension_fields"] = fields.tobytes()
        return data

    build_initial_data_with_ids._state_dump = True
    simulator_class._build_initial_data = build_initial_data_with_ids


def assign(sims, global_case, cut) -> None:
    ids_per_slab = slab_global_ids(global_case, cut)
    if len(ids_per_slab) != len(sims):
        raise ValueError(f"{len(ids_per_slab)} id sets for {len(sims)} sims")
    for sim, ids in zip(sims, ids_per_slab):
        setattr(sim, ATTRIBUTE, ids)


def dump(sims, global_case, path) -> dict:
    """The alive own particles of every sim, sorted by id: position, velocity, density (float32 as stored + the
    stored density offset), owner slab. Raises when an id is doubled or out of range; particles that no longer
    exist (killed outside the grid) are counted and their ids stored as 'missing'."""
    expected = int(global_case.initial.positions.shape[0])
    parts = {"id": [], "position": [], "velocity": [], "density": [], "slab": []}
    for slab_index, sim in enumerate(sims):
        capacities = sim.case.capacities
        pool = capacities.total_pool_capacity()
        raw = sim.readback_buffers_batch(list(FIELDS))
        position = np.frombuffer(raw["position_voxel_id"], np.float32)[:pool * 4].reshape(pool, 4)
        velocity = np.frombuffer(raw["velocity_mass"], np.float32)[:pool * 4].reshape(pool, 4)
        density = np.frombuffer(raw["density_pressure"], np.float32)[:pool * 2].reshape(pool, 2)
        extension = np.frombuffer(raw["extension_fields"], np.float32)[:pool * 4].reshape(pool, 4)
        own = slice(sim.own_first_pid(), sim.own_first_pid() + capacities.own_pool_size)
        alive = (velocity[own, 3] > 0) & (position[own, 3] > 0.5)
        ids = (np.rint(extension[own, 2][alive]).astype(np.int64) * ID_BASE
               + np.rint(extension[own, 3][alive]).astype(np.int64))
        parts["id"].append(ids)
        parts["position"].append(position[own, 0:3][alive])
        parts["velocity"].append(velocity[own, 0:3][alive])
        parts["density"].append(density[own, 0][alive])
        parts["slab"].append(np.full(ids.size, slab_index, dtype=np.uint8))
    merged = {name: np.concatenate(values) for name, values in parts.items()}
    order = np.argsort(merged["id"], kind="stable")
    merged = {name: values[order] for name, values in merged.items()}
    counts = np.bincount(np.clip(merged["id"], 0, expected - 1), minlength=expected)
    if (merged["id"].size and (merged["id"].min() < 0 or merged["id"].max() >= expected)) or (counts > 1).any():
        raise RuntimeError(f"state dump: {merged['id'].size:,} alive particles for {expected:,} ids "
                           f"({int((counts > 1).sum())} doubled); a particle that crossed the cut keeps its id "
                           f"only with V13_TRANSPORT_EXTENSION=1")
    merged["missing"] = np.flatnonzero(counts == 0)
    np.savez(path, **merged)
    return {"particles": int(merged["id"].size), "missing": int(merged["missing"].size),
            "per_slab": [int((merged["slab"] == index).sum()) for index in range(len(sims))]}


def compare(reference_path, other_path) -> dict:
    with np.load(reference_path) as a, np.load(other_path) as b:
        if not np.array_equal(a["id"], b["id"]):
            raise RuntimeError("the dumps do not hold the same ids")
        result = {}
        for name in ("position", "velocity", "density"):
            difference = np.abs(b[name].astype(np.float64) - a[name].astype(np.float64))
            result[name] = {"max": float(difference.max()), "rms": float(np.sqrt((difference ** 2).mean())),
                            "identical": int((difference == 0).all(axis=-1).sum() if difference.ndim > 1
                                             else (difference == 0).sum()),
                            "count": int(difference.shape[0])}
        result["moved_slab"] = int((a["slab"] != b["slab"]).sum())
    return result


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    reference = sys.argv[1]
    for other in sys.argv[2:]:
        result = compare(reference, other)
        print(f"{other} against {reference}: {result['moved_slab']:,} particles on another slab")
        for name in ("position", "velocity", "density"):
            entry = result[name]
            print(f"  {name:9s} max |diff| {entry['max']:.3e}  rms {entry['rms']:.3e}  identical "
                  f"{entry['identical']:,} / {entry['count']:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
