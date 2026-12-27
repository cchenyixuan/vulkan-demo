"""
balance_v7.py - dynamic load balancing of a two-slab chain: the cut follows the fluid (ported from the v13 worktree).

The slabs come from ``partition_v7.compute_balanced_pair_partition``: both grids are anchored at the cut, so a
moved cut changes only each grid's origin in x (see the block comment there). ``PairBalancer`` is called by the
orchestrator after every periodic defrag (``ChainOrchestratorV7.after_defrag``), with the queues drained and each
slab's own particles packed in voxel-id order (x slowest). One call:

  1. reads both slabs' ``inside_particle_count`` and sums it per voxel column: the particles per global column,
     minus the walls (which never move: their per-column count is taken from the initial condition) = the fluid;
  2. places the cut where the initial partition would place it for the current fluid (``nearest_cut``), limited
     to ``max_columns`` per call and to the minimum slab width;
  3. if the cut moves by at least ``min_columns``: the columns that change sides are one contiguous pid block of
     the donor (its first own columns, or its last). The block's nine restart fields are read back, written
     behind the receiver's packed particles and zeroed in the donor; both slabs get their new origin, rebuild
     their voxel lists from the positions (``SphSimulatorV7.revoxelize``) and defrag once more.

The particle state is the one a restart from a saved step-boundary state would load (the same nine fields), so
the next frame is the next step of the same run; only the pid order, hence the summation order, changes.

wall_boundary crossing: the pool holds the fluid only (the walls are in the wall store), so every particle is
fluid and npf = np; a moved cut also moves the window of the wall store's per-voxel tables
(SphSimulatorV7.write_dynamic_origin_x).

Modes: ``npf`` balances the fluid particles (walls subtracted), ``np`` all particles. ``weights`` are the slabs'
shares (equal for two equal cards).

``time`` balances the measured load instead of a particle count: the runner hands in, before each check, the last
step's compute time and waiting time of both cards (``observe_timing``; GPU timestamps of utils/bench_v7). The
card with the shorter compute time waits for the other one; half the difference of the two compute times is the
work per step to hand to it. The work is turned into columns with the donor's measured cost per fluid particle, and
the number of columns whose cost comes nearest is moved (none when less than half a column is missing). ``weights``
are not used: unequal cards balance by themselves. The waiting times are logged, not used: in the one sampled step
(the last before the queues drain) both cards often show none although their compute times differ.
"""
from __future__ import annotations

import time

import numpy as np

from experiment.v7.utils.case_v7 import KIND_FLUID
from experiment.v7.utils.partition_v7 import (
    MINIMUM_OWN_COLUMNS_BALANCED,
    balanced_origin_x,
    nearest_cut,
)

BALANCE_MODES = ("npf", "np", "time")
POOL_FILL_LIMIT = 0.97          # a receiver is never filled beyond this share of its own pool (install tail)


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
    partition's rule, partition_v7.chain_cuts_from_counts for two slabs), clamped to the minimum width."""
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
        counts = self.sims[slab_index].readback_voxel_counts()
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
