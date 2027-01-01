"""
balance_v13.py - dynamic load balancing of a two-slab chain: the cut follows the fluid (V13).

The slabs come from ``partition_v13.compute_balanced_pair_partition``: both grids are anchored at the cut, so a
moved cut changes only each grid's origin in x (see the block comment there). ``PairBalancer`` is called by the
orchestrator after every periodic defrag (``ChainOrchestratorV13.after_defrag``), with the queues drained and each
slab's own particles packed in voxel-id order (x slowest). One call:

  1. reads both slabs' ``inside_particle_count`` and sums it per voxel column: the particles per global column,
     minus the walls (which never move: their per-column count is taken from the initial condition) = the fluid;
  2. places the cut where the initial partition would place it for the current fluid (``nearest_cut``), limited
     to ``max_columns`` per call and to the minimum slab width;
  3. if the cut moves by at least ``min_columns``: the columns that change sides are one contiguous pid block of
     the donor (its first own columns, or its last). The block's nine restart fields are read back, written
     behind the receiver's packed particles and zeroed in the donor; both slabs get their new origin, rebuild
     their voxel lists from the positions (``SphSimulatorV13.revoxelize``) and defrag once more.

The particle state is the one a restart from a saved step-boundary state would load (the same nine fields), so
the next frame is the next step of the same run; only the pid order, hence the summation order, changes.

Modes: ``npf`` balances the fluid particles (walls subtracted), ``np`` all particles. ``weights`` are the slabs'
shares (equal for two equal cards).

``time`` balances the measured load instead of a particle count: the runner hands in, before each check, the last
step's compute time and waiting time of both cards (``observe_timing``; GPU timestamps of utils/bench_v13). The
card with the shorter compute time waits for the other one; half the difference of the two compute times is the
work per step to hand to it. The work is turned into columns with the donor's measured cost per fluid particle, and
the number of columns whose cost comes nearest is moved (none when less than half a column is missing). ``weights``
are not used: unequal cards balance by themselves. The waiting times are logged, not used: in the one sampled step
(the last before the queues drain) both cards often show none although their compute times differ.
"""
from __future__ import annotations

import time

import numpy as np

from experiment.v13.utils.case_v13 import KIND_FLUID
from experiment.v13.utils.parallel_v13 import run_on_threads
from experiment.v13.utils.partition_v13 import (
    MINIMUM_OWN_COLUMNS_BALANCED,
    apply_dynamic_grid_values,
    balanced_origin_x,
    dynamic_grid_values,
    nearest_cut,
)

BALANCE_MODES = ("npf", "np", "time")
POOL_FILL_LIMIT = 0.97          # a receiver is never filled beyond this share of its own pool (install tail)
POOL_COMFORT = 0.80             # ChainBalancer: a slab predicted above this share of its pool gives up columns


def initial_column_histograms(global_case) -> tuple[np.ndarray, np.ndarray]:
    """(all particles, fluid particles) per global voxel column of the initial condition (the partition's binning)."""
    grid_nx = global_case.grid.grid_dimension_x
    h = global_case.physics.smoothing_length
    columns = np.floor((global_case.initial.positions[:, 0] - global_case.grid.origin_x) / h).astype(np.int64)
    np.clip(columns, 0, grid_nx - 1, out=columns)
    fluid_groups = np.array([index for index, material in enumerate(global_case.materials)
                             if material.kind == KIND_FLUID], dtype=global_case.initial.material_group.dtype)
    fluid = np.isin(global_case.initial.material_group, fluid_groups)
    return (np.bincount(columns, minlength=grid_nx).astype(np.int64),
            np.bincount(columns[fluid], minlength=grid_nx).astype(np.int64))


def target_cut(load_per_column: np.ndarray, weights, minimum_own_columns: int) -> int:
    """The cut column for the current load: the column boundary nearest weights[0]'s share (the initial
    partition's rule, partition_v13.chain_cuts_from_counts for two slabs), clamped to the minimum width."""
    grid_nx = len(load_per_column)
    total = int(load_per_column.sum())
    if total <= 0:
        raise ValueError("no load to balance")
    target = max(1, int(total * (weights[0] / (weights[0] + weights[1]))))
    cut = nearest_cut(np.cumsum(load_per_column), target)
    return max(minimum_own_columns, min(cut, grid_nx - minimum_own_columns))


class PairBalancer:
    def __init__(self, global_case, chain, sims, weights, *, mode: str = "npf", min_columns: int = 1,
                 max_columns: int = 4, minimum_own_columns: int = MINIMUM_OWN_COLUMNS_BALANCED,
                 forced_shifts=None, verbose: bool = True) -> None:
        if mode not in BALANCE_MODES:
            raise ValueError(f"balance mode {mode!r}, expected one of {BALANCE_MODES}")
        if len(sims) != 2 or len(chain.slabs) != 2 or not all(sim.dynamic_origin for sim in sims):
            raise ValueError("PairBalancer needs the two sims of compute_balanced_pair_partition")
        if min_columns < 1 or max_columns < min_columns:
            raise ValueError("need 1 <= min_columns <= max_columns")
        self.global_case, self.chain, self.sims = global_case, chain, list(sims)
        self.weights = [float(weight) for weight in weights]
        self.mode, self.min_columns, self.max_columns = mode, int(min_columns), int(max_columns)
        self.minimum_own_columns = int(minimum_own_columns)
        self.verbose = verbose
        self.grid_nx = int(global_case.grid.grid_dimension_x)
        self.voxels_per_column = int(global_case.grid.grid_dimension_y) * int(global_case.grid.grid_dimension_z)
        self.ghost_layers = int(chain.slabs[0].ghost_grid.ghost_layers)
        self.cut = int(chain.cuts[0])
        all_particles, fluid = initial_column_histograms(global_case)
        self.wall_per_column = all_particles - fluid
        # test switch: these shifts in turn (repeated) instead of the load's target
        self.forced_shifts = [int(shift) for shift in forced_shifts] if forced_shifts else None
        self.events: list[dict] = []
        self.checks = 0
        self._timing = None          # mode time: (frame, per slab {busy_ms, wait_ms}) of the last step before a check

    # ---------------------------------------------------------------- reading the current distribution

    def local_column_counts(self, slab_index: int) -> np.ndarray:
        """Particles per local voxel column of one slab (its whole grid, ghost columns included)."""
        counts = self.sims[slab_index].voxel_counts_after_defrag()
        local_nx = self.grid_nx + self.ghost_layers
        if counts.shape[0] != local_nx * self.voxels_per_column + 1:
            raise RuntimeError(f"slab {slab_index}: {counts.shape[0]} voxel slots, expected "
                               f"{local_nx * self.voxels_per_column + 1}")
        return counts[1:].reshape(local_nx, self.voxels_per_column).sum(axis=1, dtype=np.int64)

    def first_own_local_column(self, slab_index: int) -> int:
        return 0 if slab_index == 0 else self.ghost_layers

    def global_column_of_local(self, slab_index: int, local_column: int) -> int:
        return local_column + self.cut - (self.grid_nx if slab_index == 0 else self.ghost_layers)

    def distribution(self) -> dict:
        """The current particles per global column, per slab alive counts, and the particles in the empty
        columns outside the domain (leaked past the domain's ends in x)."""
        per_column = np.zeros(self.grid_nx, dtype=np.int64)
        own_local, alive, outside = [], [], 0
        for slab_index in (0, 1):
            local = self.local_column_counts(slab_index)
            first = self.first_own_local_column(slab_index)
            own = local[first:first + self.grid_nx]                    # the slab's own-capable columns
            global_first = self.global_column_of_local(slab_index, first)
            inside_low, inside_high = max(0, -global_first), min(self.grid_nx, self.grid_nx - global_first)
            per_column[global_first + inside_low:global_first + inside_high] += own[inside_low:inside_high]
            outside += int(own[:inside_low].sum() + own[inside_high:].sum())
            own_local.append(own)
            alive.append(int(own.sum()))
        return {"per_column": per_column, "own_local": own_local, "alive": alive, "outside": outside}

    def load(self, per_column: np.ndarray) -> np.ndarray:
        if self.mode == "np":
            return per_column
        return np.maximum(per_column - self.wall_per_column, 0)

    # ---------------------------------------------------------------- mode time

    def observe_timing(self, frame_n: int, per_slab: list) -> None:
        """The last executed step's timing of both cards, read by the runner at the defrag boundary before the
        defrag: per slab {"busy_ms": phase A + B + C, "wait_ms": the gaps between its phases}."""
        if len(per_slab) != 2:
            raise ValueError("observe_timing needs the two slabs' timing")
        self._timing = (int(frame_n), [dict(entry) for entry in per_slab])

    def _time_shift(self, frame_n: int, load: np.ndarray) -> tuple[int, dict]:
        """The cut shift the measured waiting asks for, and what it was computed from.

        work = (compute_1 - compute_0) / 2 is the compute time per step to hand to card 0 (negative: to card 1):
        in a steady chain the card that computes less waits that difference for the other one. The donor's
        columns next to the cut cost (its compute time / its fluid particles) x their fluid particles each; the
        shift is the number of columns whose summed cost is nearest the work."""
        if self._timing is None or self._timing[0] != frame_n:
            raise RuntimeError(f"balance mode time: no timing observed for the check at frame {frame_n}")
        timing = self._timing[1]
        busy = [float(entry["busy_ms"]) for entry in timing]
        wait = [float(entry["wait_ms"]) for entry in timing]
        work = (busy[1] - busy[0]) / 2.0
        detail = {"busy_ms": busy, "wait_ms": wait, "work_ms": work, "column_cost_ms": 0.0}
        if work == 0.0:
            return 0, detail
        donor = 1 if work > 0.0 else 0                  # the busier card gives the columns next to the cut
        donor_load = float(load[self.cut:].sum() if donor == 1 else load[:self.cut].sum())
        if donor_load <= 0.0:
            return 0, detail
        cost_per_particle = busy[donor] / donor_load
        if donor == 1:
            columns = load[self.cut:self.cut + self.max_columns]
        else:
            columns = load[max(0, self.cut - self.max_columns):self.cut][::-1]
        costs = np.concatenate([[0.0], np.cumsum(columns.astype(np.float64) * cost_per_particle)])
        count = int(np.argmin(np.abs(costs - abs(work))))
        detail["column_cost_ms"] = float(costs[1]) if len(costs) > 1 else 0.0
        return (count if donor == 1 else -count), detail

    # ---------------------------------------------------------------- one check

    def on_defrag_boundary(self, frame_n: int) -> dict:
        """Called after a periodic defrag. Returns the record of this check (moved or not)."""
        started = time.perf_counter()
        self.checks += 1
        state = self.distribution()
        load = self.load(state["per_column"])
        timing_detail = None
        if self.mode == "time":
            shift, timing_detail = self._time_shift(frame_n, load)
            wanted = max(self.minimum_own_columns, min(self.cut + shift, self.grid_nx - self.minimum_own_columns))
            shift = wanted - self.cut
        else:
            wanted = target_cut(load, self.weights, self.minimum_own_columns)
            shift = max(-self.max_columns, min(self.max_columns, wanted - self.cut))
        if self.forced_shifts is not None:
            shift = self.forced_shifts[(self.checks - 1) % len(self.forced_shifts)]
            low, high = self.minimum_own_columns, self.grid_nx - self.minimum_own_columns
            shift = max(low, min(high, self.cut + shift)) - self.cut
        share_before = self._left_share(load, self.cut)
        record = {"frame": int(frame_n), "cut_before": self.cut, "cut_wanted": int(wanted), "shift": 0,
                  "alive_before": list(state["alive"]), "left_share_before": share_before,
                  "outside_domain": state["outside"]}
        if timing_detail is not None:
            record.update(timing_detail)
        if abs(shift) >= self.min_columns:
            shift = self._fit_to_pool(shift, state)
        if abs(shift) >= self.min_columns:
            record.update(self._move(shift, state))
            record["left_share_after"] = self._left_share(load, self.cut)
        record["cut_after"] = self.cut
        record["milliseconds"] = (time.perf_counter() - started) * 1e3
        self.events.append(record)
        if self.verbose:
            print(self.describe(record), flush=True)
        return record

    def _left_share(self, load: np.ndarray, cut: int) -> float:
        total = float(load.sum())
        return float(load[:cut].sum()) / total if total > 0 else 0.0

    def _block_count(self, shift: int, state: dict) -> int:
        """Particles in the columns that change sides for ``shift`` (> 0: slab 1 gives its first columns)."""
        if shift > 0:
            return int(state["own_local"][1][:shift].sum())
        return int(state["own_local"][0][self.grid_nx + shift:].sum())

    def _fit_to_pool(self, shift: int, state: dict) -> int:
        """Reduce the shift until the receiver's pool takes the block."""
        receiver = 0 if shift > 0 else 1
        limit = int(self.sims[receiver].case.capacities.own_pool_size * POOL_FILL_LIMIT)
        while shift != 0 and state["alive"][receiver] + self._block_count(shift, state) > limit:
            shift -= 1 if shift > 0 else -1
        return shift

    def _move(self, shift: int, state: dict) -> dict:
        donor, receiver = (1, 0) if shift > 0 else (0, 1)
        donor_sim, receiver_sim = self.sims[donor], self.sims[receiver]
        block = self._block_count(shift, state)
        alive_donor, alive_receiver = state["alive"][donor], state["alive"][receiver]
        # the donor's block: its first own columns are its first pids, its last columns its last alive pids
        first_pid = donor_sim.own_first_pid() + (0 if donor == 1 else alive_donor - block)
        timing = {}
        clock = time.perf_counter()
        payloads = donor_sim.readback_particle_range(first_pid, block)
        timing["readback_ms"] = (time.perf_counter() - clock) * 1e3
        self._check_block(donor, shift, payloads, block)
        clock = time.perf_counter()
        receiver_sim.upload_particle_range(receiver_sim.own_first_pid() + alive_receiver, payloads)
        donor_sim.zero_particle_range(first_pid, block)
        timing["upload_ms"] = (time.perf_counter() - clock) * 1e3
        new_cut = self.cut + shift
        clock = time.perf_counter()
        revoxelized = []
        for slab_index, sim, alive in ((donor, donor_sim, alive_donor - block),
                                       (receiver, receiver_sim, alive_receiver + block)):
            sim.write_dynamic_origin_x(balanced_origin_x(self.global_case, new_cut, slab_index, self.ghost_layers))
            revoxelized.append((slab_index, sim.revoxelize(alive)))
        timing["revoxelize_ms"] = (time.perf_counter() - clock) * 1e3
        self.cut = new_cut
        self.chain.cuts[0] = new_cut
        for slab_index, geometry in enumerate(self.chain.geometry):
            first = new_cut - self.grid_nx if slab_index == 0 else new_cut
            geometry.own_global_first_column, geometry.own_global_last_column = first, first + self.grid_nx - 1
        alive_after = [0, 0]
        alive_after[donor], alive_after[receiver] = alive_donor - block, alive_receiver + block
        return {"shift": int(shift), "moved_particles": int(block), "donor": donor, "alive_after": alive_after,
                "moved_megabytes": sum(len(payload) for payload in payloads.values()) / 2 ** 20,
                "seam_clamped": {slab_index: result["seam_clamped"] for slab_index, result in revoxelized},
                **timing}

    def _check_block(self, donor: int, shift: int, payloads: dict, block: int) -> None:
        """Every particle of the block must be alive and lie in the donor's columns that change sides."""
        rows = np.frombuffer(payloads["position_voxel_id"], dtype=np.float32).reshape(-1, 4)
        masses = np.frombuffer(payloads["velocity_mass"], dtype=np.float32).reshape(-1, 4)[:, 3]
        if rows.shape[0] != block:
            raise RuntimeError(f"balance: read {rows.shape[0]:,} particles, expected {block:,}")
        if block == 0:
            return
        columns = (np.rint(rows[:, 3]).astype(np.int64) - 1) // self.voxels_per_column
        first = self.first_own_local_column(donor)
        low, high = (first, first + shift - 1) if shift > 0 else (first + self.grid_nx + shift, first + self.grid_nx - 1)
        if int((masses <= 0).sum()) or int(columns.min()) < low or int(columns.max()) > high:
            raise RuntimeError(
                f"balance: the donor's pid block is not the columns [{low}, {high}] (columns "
                f"{int(columns.min())}..{int(columns.max())}, {int((masses <= 0).sum())} dead rows): the own "
                f"particles are not packed in voxel-id order")

    # ---------------------------------------------------------------- reporting

    def describe(self, record: dict) -> str:
        text = (f"[balance] frame {record['frame']}: cut {record['cut_before']} -> {record['cut_after']} "
                f"(wanted {record['cut_wanted']}), left share {100 * record['left_share_before']:.2f} %")
        if record["shift"]:
            text += (f" -> {100 * record['left_share_after']:.2f} %, moved {record['moved_particles']:,} particles "
                     f"({record['moved_megabytes']:.1f} MiB) from slab {record['donor']}, alive "
                     f"{record['alive_after'][0]:,} / {record['alive_after'][1]:,}, {record['milliseconds']:.0f} ms "
                     f"(read {record['readback_ms']:.0f}, write {record['upload_ms']:.0f}, "
                     f"revoxelize + defrag {record['revoxelize_ms']:.0f})")
        else:
            text += f", no move, alive {record['alive_before'][0]:,} / {record['alive_before'][1]:,}"
        if record["outside_domain"]:
            text += f"; {record['outside_domain']:,} particles outside the domain in x"
        if "work_ms" in record:
            text += (f"; last step: compute {record['busy_ms'][0]:.2f} / {record['busy_ms'][1]:.2f} ms, waiting "
                     f"{record['wait_ms'][0]:.2f} / {record['wait_ms'][1]:.2f} ms -> {record['work_ms']:+.2f} ms to card 0, "
                     f"first column {record['column_cost_ms']:.2f} ms")
        return text

    def summary(self) -> dict:
        moves = [record for record in self.events if record["shift"]]
        timed = [record for record in self.events if "wait_ms" in record]
        waiting = ({"wait_ms_mean_0": float(np.mean([record["wait_ms"][0] for record in timed])),
                    "wait_ms_mean_1": float(np.mean([record["wait_ms"][1] for record in timed]))} if timed else {})
        return {"mode": self.mode, "checks": self.checks, "moves": len(moves), **waiting,
                "columns_moved": sum(abs(record["shift"]) for record in moves),
                "particles_moved": sum(record["moved_particles"] for record in moves),
                "milliseconds_in_checks": sum(record["milliseconds"] for record in self.events),
                "milliseconds_in_moves": sum(record["milliseconds"] for record in moves),
                "cut_first": self.events[0]["cut_before"] if self.events else self.cut, "cut_last": self.cut,
                "left_share_worst": max((abs(record["left_share_before"] - self.weights[0] / sum(self.weights))
                                         for record in self.events), default=0.0),
                "outside_domain_last": self.events[-1]["outside_domain"] if self.events else 0}


# ======================================================================================================================
# N slabs on run-time grids (claude/v13_dynamic_balance_plan.md section 8)
# ======================================================================================================================

def chain_target_cuts(load_per_column: np.ndarray, weights, minimum_own_columns: int) -> list[int]:
    """The cuts for the current load: cut j at the column boundary nearest the share of weights[0..j], then every
    slab at least ``minimum_own_columns`` wide (left to right, then right to left)."""
    grid_nx = len(load_per_column)
    slab_count = len(weights)
    if slab_count * minimum_own_columns > grid_nx:
        raise ValueError(f"{slab_count} slabs of {minimum_own_columns} columns do not fit {grid_nx} columns")
    total = int(load_per_column.sum())
    if total <= 0:
        raise ValueError("no load to balance")
    cumulative = np.cumsum(load_per_column)
    weight_sum = float(sum(weights))
    cuts, share = [], 0.0
    for weight in weights[:-1]:
        share += float(weight) / weight_sum
        cuts.append(nearest_cut(cumulative, max(1, int(total * share))))
    return fit_chain_cuts(cuts, grid_nx, minimum_own_columns)


def fit_chain_cuts(cuts, grid_nx: int, minimum_own_columns: int) -> list[int]:
    """Push the cuts apart until every slab has ``minimum_own_columns`` columns."""
    cuts = [int(cut) for cut in cuts]
    for index in range(len(cuts)):
        cuts[index] = max(cuts[index], (cuts[index - 1] if index else 0) + minimum_own_columns)
    for index in range(len(cuts) - 1, -1, -1):
        cuts[index] = min(cuts[index], (cuts[index + 1] if index + 1 < len(cuts) else grid_nx) - minimum_own_columns)
    return cuts


class ChainBalancer:
    """Dynamic load balancing of an N-slab chain built by partition_v13.compute_balanced_chain_partition (every slab
    on a run-time grid anchored at its leading cut). After every periodic defrag: the particles per global column
    from every slab's voxel counts, the cuts where the weights' shares fall, each cut moved by at most
    ``max_columns``; then, with the pipeline drained, every block that changes sides is read from its donor (a
    contiguous pid range: a slab's first columns are its first pids, its last columns its last alive pids), the
    donors' ranges are zeroed, the blocks appended to their receivers, every slab gets its new origin / column
    count / seam constants (write_dynamic_grid) and rebuilds its voxel lists (revoxelize + defrag)."""

    def __init__(self, global_case, chain, sims, weights, *, mode: str = "npf", min_columns: int = 1,
                 max_columns: int = 4, minimum_own_columns: int = 6, forced_shifts=None,
                 verbose: bool = True) -> None:
        if mode not in ("npf", "np"):
            raise ValueError(f"ChainBalancer mode {mode!r}: npf or np")
        if len(sims) != len(chain.slabs) or len(sims) < 2 or not all(sim.dynamic_grid for sim in sims):
            raise ValueError("ChainBalancer needs the sims of compute_balanced_chain_partition (two or more)")
        if min_columns < 1 or max_columns < min_columns:
            raise ValueError("need 1 <= min_columns <= max_columns")
        self.global_case, self.chain, self.sims = global_case, chain, list(sims)
        self.weights = [float(weight) for weight in weights]
        self.mode, self.min_columns, self.max_columns = mode, int(min_columns), int(max_columns)
        self.minimum_own_columns = int(minimum_own_columns)
        self.verbose = verbose
        self.grid_nx = int(global_case.grid.grid_dimension_x)
        self.voxels_per_column = int(global_case.grid.grid_dimension_y) * int(global_case.grid.grid_dimension_z)
        self.cuts = [int(cut) for cut in chain.cuts]
        all_particles, fluid = initial_column_histograms(global_case)
        self.wall_per_column = all_particles - fluid
        # test switch: forced_shifts[i] = the shifts of check i (one per cut), repeated
        self.forced_shifts = [list(entry) for entry in forced_shifts] if forced_shifts else None
        if self.forced_shifts and any(len(entry) != len(self.cuts) for entry in self.forced_shifts):
            raise ValueError(f"forced shifts need {len(self.cuts)} values per check")
        self.events: list[dict] = []
        self.checks = 0

    # ---------------------------------------------------------------- reading the current distribution

    def distribution(self) -> dict:
        """Particles per global column, per slab the particles of each own column (local order) and the alive
        count."""
        per_column = np.zeros(self.grid_nx, dtype=np.int64)
        own_local, alive = [], []
        all_counts = run_on_threads([sim.voxel_counts_after_defrag for sim in self.sims])
        for slab_index, (sim, geometry) in enumerate(zip(self.sims, self.chain.geometry)):
            counts = all_counts[slab_index]
            table_columns = int(sim.case.grid.grid_dimension_x)
            if counts.shape[0] != table_columns * self.voxels_per_column + 1:
                raise RuntimeError(f"slab {slab_index}: {counts.shape[0]} voxel slots, expected "
                                   f"{table_columns * self.voxels_per_column + 1}")
            local = counts[1:].reshape(table_columns, self.voxels_per_column).sum(axis=1, dtype=np.int64)
            first = geometry.leading_thickness
            own = local[first:first + geometry.own_column_count]
            per_column[geometry.own_global_first_column:geometry.own_global_last_column + 1] += own
            own_local.append(own)
            alive.append(int(own.sum()))
        return {"per_column": per_column, "own_local": own_local, "alive": alive}

    def load(self, per_column: np.ndarray) -> np.ndarray:
        if self.mode == "np":
            return per_column
        return np.maximum(per_column - self.wall_per_column, 0)

    def shares(self, load: np.ndarray, cuts) -> list[float]:
        total = float(load.sum())
        bounds = [0] + list(cuts) + [self.grid_nx]
        return [float(load[first:last].sum()) / total if total > 0 else 0.0
                for first, last in zip(bounds[:-1], bounds[1:])]

    # ---------------------------------------------------------------- one check

    def on_defrag_boundary(self, frame_n: int) -> dict:
        """Called after a periodic defrag. Returns the record of this check (moved or not)."""
        started = time.perf_counter()
        self.checks += 1
        state = self.distribution()
        # the balancing equalises the load (fluid), not the particles: a slab with many wall particles can fill
        # its own pool between two checks
        for slab_index, (sim, alive) in enumerate(zip(self.sims, state["alive"])):
            pool = int(sim.case.capacities.own_pool_size)
            if alive > POOL_FILL_LIMIT * pool:
                raise RuntimeError(f"balance: slab {slab_index} holds {alive:,} particles of {pool:,} own slots: "
                                   f"raise --balance-pool-share")
            if alive > 0.85 * pool and self.verbose:
                print(f"[balance] WARNING frame {frame_n}: slab {slab_index} holds {alive:,} particles of "
                      f"{pool:,} own slots ({100.0 * alive / pool:.0f} %)", flush=True)
        load = self.load(state["per_column"])
        wanted = chain_target_cuts(load, self.weights, self.minimum_own_columns)
        if self.forced_shifts is not None:
            forced = self.forced_shifts[(self.checks - 1) % len(self.forced_shifts)]
            new_cuts = [cut + shift for cut, shift in zip(self.cuts, forced)]
        else:
            new_cuts = [cut + max(-self.max_columns, min(self.max_columns, target - cut))
                        if abs(target - cut) >= self.min_columns else cut
                        for cut, target in zip(self.cuts, wanted)]
        new_cuts = fit_chain_cuts(new_cuts, self.grid_nx, self.minimum_own_columns)
        relieved = self._relieve_pools(new_cuts, state)
        if relieved != new_cuts:
            # the relief may not exceed the per-event limit either; what is left over comes at the next check
            new_cuts = fit_chain_cuts([cut + max(-self.max_columns, min(self.max_columns, target - cut))
                                       for cut, target in zip(self.cuts, relieved)],
                                      self.grid_nx, self.minimum_own_columns)
        new_cuts = self._fit_to_pools(new_cuts, state)
        shares_before = self.shares(load, self.cuts)
        record = {"frame": int(frame_n), "cuts_before": list(self.cuts), "cuts_wanted": [int(cut) for cut in wanted],
                  "shifts": [0] * len(self.cuts), "alive_before": list(state["alive"]),
                  "shares_before": shares_before}
        if new_cuts != self.cuts:
            record.update(self._move(new_cuts, state))
            record["shares_after"] = self.shares(load, self.cuts)
        record["cuts_after"] = list(self.cuts)
        record["milliseconds"] = (time.perf_counter() - started) * 1e3
        self.events.append(record)
        if self.verbose:
            print(self.describe(record), flush=True)
        return record

    def _relieve_pools(self, cuts, state: dict) -> list[int]:
        """Cuts under which no slab holds more than POOL_COMFORT of its own pool, as far as that can be had:
        the fullest slab above the mark gives one column at a time to the neighbour that stays emptier, until
        none is above it or the neighbours would pass it themselves. Counts are all particles per column."""
        cuts = list(cuts)
        per_column = state["per_column"]
        comfort = [POOL_COMFORT * sim.case.capacities.own_pool_size for sim in self.sims]
        last = len(self.sims) - 1
        for _ in range(4 * self.grid_nx):
            bounds = [0] + cuts + [self.grid_nx]
            counts = [int(per_column[first:end].sum()) for first, end in zip(bounds[:-1], bounds[1:])]
            fill = [count / room for count, room in zip(counts, comfort)]
            worst = max(range(len(fill)), key=fill.__getitem__)
            if fill[worst] <= 1.0 or bounds[worst + 1] - bounds[worst] <= self.minimum_own_columns:
                break
            options = []        # (the neighbour's fill after it took the column, cut index, direction)
            if worst > 0:
                options.append(((counts[worst - 1] + int(per_column[bounds[worst]])) / comfort[worst - 1],
                                worst - 1, +1))
            if worst < last:
                options.append(((counts[worst + 1] + int(per_column[bounds[worst + 1] - 1])) / comfort[worst + 1],
                                worst, -1))
            neighbour_fill, cut_index, direction = min(options)
            if neighbour_fill >= fill[worst]:
                break               # it would only move the problem
            cuts[cut_index] += direction
        return cuts

    def _blocks(self, new_cuts, state: dict) -> list[dict]:
        """One block per moved cut: donor, receiver, the donor's pid range (first pid relative to its own range)."""
        blocks = []
        for cut_index, (old, new) in enumerate(zip(self.cuts, new_cuts)):
            shift = new - old
            if shift == 0:
                continue
            if shift > 0:           # the right slab gives its first columns
                donor, receiver = cut_index + 1, cut_index
                count = int(state["own_local"][donor][:shift].sum())
                first = 0
            else:                   # the left slab gives its last columns
                donor, receiver = cut_index, cut_index + 1
                count = int(state["own_local"][donor][shift:].sum())
                first = state["alive"][donor] - count
            blocks.append({"cut": cut_index, "shift": shift, "donor": donor, "receiver": receiver,
                           "count": count, "first": first})
        return blocks

    def _fit_to_pools(self, new_cuts, state: dict) -> list[int]:
        """Take back, cut by cut, the moves a receiver's own pool cannot hold."""
        new_cuts = list(new_cuts)
        for _ in range(self.max_columns * len(new_cuts) + 1):
            received = [0] * len(self.sims)
            given = [0] * len(self.sims)
            blocks = self._blocks(new_cuts, state)
            for block in blocks:
                received[block["receiver"]] += block["count"]
                given[block["donor"]] += block["count"]
            over = [index for index, sim in enumerate(self.sims)
                    # appended blocks go behind the current alive rows, before the donor's rows are packed away
                    if state["alive"][index] + received[index]
                    > int(sim.case.capacities.own_pool_size * POOL_FILL_LIMIT)]
            if not over:
                return new_cuts
            for block in blocks:
                if block["receiver"] in over:
                    new_cuts[block["cut"]] -= 1 if block["shift"] > 0 else -1
        raise RuntimeError("balance: the receivers' pools cannot take any move")

    def _move(self, new_cuts, state: dict) -> dict:
        timing = {}
        blocks = self._blocks(new_cuts, state)
        clock = time.perf_counter()
        def read_blocks_of(donor: int):         # every block is read before anything is changed
            donor_sim = self.sims[donor]
            for block in blocks:
                if block["donor"] == donor:
                    block["payloads"] = donor_sim.readback_particle_range(
                        donor_sim.own_first_pid() + block["first"], block["count"])
                    self._check_block(block)

        run_on_threads([lambda donor=donor: read_blocks_of(donor)
                        for donor in sorted({block["donor"] for block in blocks})])
        timing["readback_ms"] = (time.perf_counter() - clock) * 1e3
        clock = time.perf_counter()
        alive_after = list(state["alive"])
        append_at = list(state["alive"])
        operations = {slab_index: [] for slab_index in range(len(self.sims))}       # per slab, in order
        for block in blocks:
            donor_sim, receiver_sim = self.sims[block["donor"]], self.sims[block["receiver"]]
            operations[block["donor"]].append(
                lambda sim=donor_sim, block=block: sim.zero_particle_range(
                    sim.own_first_pid() + block["first"], block["count"]))
            operations[block["receiver"]].append(
                lambda sim=receiver_sim, block=block, at=append_at[block["receiver"]]: sim.upload_particle_range(
                    sim.own_first_pid() + at, block["payloads"]))
            append_at[block["receiver"]] += block["count"]
            alive_after[block["donor"]] -= block["count"]
            alive_after[block["receiver"]] += block["count"]
        run_on_threads([lambda work=work: [operation() for operation in work]
                        for work in operations.values() if work])
        timing["upload_ms"] = (time.perf_counter() - clock) * 1e3

        clock = time.perf_counter()
        old_ranges = [(geometry.own_global_first_column, geometry.own_global_last_column)
                      for geometry in self.chain.geometry]
        bounds = [0] + list(new_cuts) + [self.grid_nx]
        for geometry, first, last in zip(self.chain.geometry, bounds[:-1], bounds[1:]):
            geometry.own_global_first_column, geometry.own_global_last_column = first, last - 1
        seam_clamped = {}
        touched = {block["donor"] for block in blocks} | {block["receiver"] for block in blocks}

        def regrid(slab_index: int) -> None:
            sim, geometry = self.sims[slab_index], self.chain.geometry[slab_index]
            values = dynamic_grid_values(self.global_case, self.chain.geometry, slab_index)
            current = sim.dynamic_grid_payload()
            apply_dynamic_grid_values(sim.case, values)
            if sim.dynamic_grid_payload() != current:
                sim.write_dynamic_grid()        # also a slab that only got a new voxel-id offset to its neighbour
            if slab_index in touched or old_ranges[slab_index] != (geometry.own_global_first_column,
                                                                    geometry.own_global_last_column):
                seam_clamped[slab_index] = sim.revoxelize(alive_after[slab_index])["seam_clamped"]

        run_on_threads([lambda slab_index=slab_index: regrid(slab_index)
                        for slab_index in range(len(self.sims))])
        timing["revoxelize_ms"] = (time.perf_counter() - clock) * 1e3
        shifts = [new - old for old, new in zip(self.cuts, new_cuts)]
        self.cuts = list(new_cuts)
        self.chain.cuts[:] = self.cuts
        return {"shifts": shifts, "moved_particles": int(sum(block["count"] for block in blocks)),
                "blocks": [{key: block[key] for key in ("cut", "shift", "donor", "receiver", "count")}
                           for block in blocks],
                "alive_after": alive_after,
                "moved_megabytes": sum(len(payload) for block in blocks
                                       for payload in block["payloads"].values()) / 2 ** 20,
                "seam_clamped": seam_clamped, **timing}

    def _check_block(self, block: dict) -> None:
        """Every particle of a block must be alive and lie in the donor's columns that change sides."""
        rows = np.frombuffer(block["payloads"]["position_voxel_id"], dtype=np.float32).reshape(-1, 4)
        masses = np.frombuffer(block["payloads"]["velocity_mass"], dtype=np.float32).reshape(-1, 4)[:, 3]
        if rows.shape[0] != block["count"]:
            raise RuntimeError(f"balance: read {rows.shape[0]:,} particles, expected {block['count']:,}")
        if block["count"] == 0:
            return
        geometry = self.chain.geometry[block["donor"]]
        columns = (np.rint(rows[:, 3]).astype(np.int64) - 1) // self.voxels_per_column
        first = geometry.leading_thickness
        width, shift = geometry.own_column_count, block["shift"]
        low, high = (first, first + shift - 1) if shift > 0 else (first + width + shift, first + width - 1)
        if int((masses <= 0).sum()) or int(columns.min()) < low or int(columns.max()) > high:
            raise RuntimeError(
                f"balance: slab {block['donor']}'s pid block is not its columns [{low}, {high}] (columns "
                f"{int(columns.min())}..{int(columns.max())}, {int((masses <= 0).sum())} dead rows): the own "
                f"particles are not packed in voxel-id order")

    # ---------------------------------------------------------------- reporting

    def describe(self, record: dict) -> str:
        shares = " / ".join(f"{100 * share:.1f}" for share in record["shares_before"])
        text = (f"[balance] frame {record['frame']}: cuts {record['cuts_before']} -> {record['cuts_after']} "
                f"(wanted {record['cuts_wanted']}), shares {shares} %")
        if any(record["shifts"]):
            after = " / ".join(f"{100 * share:.1f}" for share in record["shares_after"])
            text += (f" -> {after} %, moved {record['moved_particles']:,} particles "
                     f"({record['moved_megabytes']:.1f} MiB) in {len(record['blocks'])} block(s), alive "
                     + " / ".join(f"{count:,}" for count in record["alive_after"])
                     + f", {record['milliseconds']:.0f} ms (read {record['readback_ms']:.0f}, write "
                       f"{record['upload_ms']:.0f}, grids + revoxelize + defrag {record['revoxelize_ms']:.0f})")
        else:
            text += ", no move, alive " + " / ".join(f"{count:,}" for count in record["alive_before"])
        return text

    def summary(self) -> dict:
        moves = [event for event in self.events if any(event["shifts"])]
        even = 1.0 / len(self.sims)
        return {"mode": self.mode, "slabs": len(self.sims), "checks": len(self.events), "moves": len(moves),
                "columns_moved": int(sum(abs(shift) for event in moves for shift in event["shifts"])),
                "particles_moved": int(sum(event["moved_particles"] for event in moves)),
                "milliseconds_in_checks": round(sum(event["milliseconds"] for event in self.events)),
                "milliseconds_in_moves": round(sum(event["milliseconds"] for event in moves)),
                "cuts_first": self.events[0]["cuts_before"] if self.events else list(self.cuts),
                "cuts_last": list(self.cuts),
                "share_worst": round(max((abs(share - even) for event in self.events
                                          for share in event["shares_before"]), default=0.0), 5)}
