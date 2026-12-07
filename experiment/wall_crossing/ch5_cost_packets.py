"""
ch5_cost_packets.py - the halo packets of a chain run (5.5.4 B): runs a checkout's own experiment/v7/_run_v7_chain_bench.py
in this process, unchanged, and keeps a reference to every transport worker it builds, so that after the run the
packet sizes can be read off the workers:

  - per direction (worker), the host-copy bytes per step (the live part of the sender's staging, the worker's own
    count-aware accounting = total_copy_bytes / copy_frame_count) and the DMA size (the whole staging, fixed);
  - with V7_POOL_PEAKS=1 in the environment (the solver's existing diagnostic, off by default: the worker then reads
    every frame's live slot count of each pool region of the packet), the particles of every region per step and the
    bytes per particle of the region (the sum of its segments' strides).

    python <head>/experiment/wall_crossing/ch5_cost_packets.py <checkout> <out.json> <chain bench arguments...>

Started by ch5_cost.py packets (not a timed run: the V7_POOL_PEAKS reads sit on the worker's critical path).
"""

from __future__ import annotations

import json
import os
import pathlib
import runpy
import sys


def main() -> int:
    tree = pathlib.Path(sys.argv[1]).resolve()
    out_path = pathlib.Path(sys.argv[2]).resolve()
    bench_arguments = sys.argv[3:]
    sys.path[0] = str(tree)              # not this script's directory: `experiment` is the checkout's
    os.chdir(tree)
    from experiment.v7.utils import transport_v7

    workers = []
    original_init = transport_v7.GhostMigrationWorker.__init__

    def recording_init(self, *arguments, **keywords):
        original_init(self, *arguments, **keywords)
        workers.append(self)

    transport_v7.GhostMigrationWorker.__init__ = recording_init
    bench = tree / "experiment" / "v7" / "_run_v7_chain_bench.py"
    sys.argv = [str(bench)] + bench_arguments
    exit_code = 0
    error = None
    try:
        runpy.run_path(str(bench), run_name="__main__")
    except SystemExit as stop:
        exit_code = int(stop.code or 0)
    except Exception as failure:          # the workers' numbers are still read; the run is marked failed
        exit_code, error = 1, f"{type(failure).__name__}: {failure}"

    records = []
    for worker in workers:
        frames = max(1, worker.copy_frame_count)
        fixed = sum(size for _, size, _, count_offset in worker._copy_plan if count_offset is None)
        regions = {}
        for region, count_offset in worker._region_words:
            stride = sum(stride for _, _, stride, offset in worker._copy_plan if offset == count_offset)
            counts = worker.region_counts.get(region, [])
            regions[region] = {"bytes_per_particle": stride, "capacity": worker.region_capacity.get(region),
                               "frames": len(counts),
                               "particles_mean": (sum(counts) / len(counts)) if counts else None,
                               "particles_min": min(counts) if counts else None,
                               "particles_max": max(counts) if counts else None}
        modelled = fixed + sum(region["bytes_per_particle"] * (region["particles_mean"] or 0.0)
                               for region in regions.values())
        records.append({"label": worker.label, "source_direction": worker.source_direction,
                        "dest_direction": worker.dest_direction, "frames": worker.copy_frame_count,
                        "host_copy_bytes_per_step": worker.total_copy_bytes / frames,
                        "dma_bytes": worker.staging_bytes, "fixed_bytes": fixed,
                        "count_aware": worker._count_aware, "regions": regions,
                        "particles_per_step": sum((region["particles_mean"] or 0.0) for region in regions.values()),
                        "modelled_bytes_per_step": modelled})
    out_path.write_text(json.dumps({"tree": str(tree), "arguments": bench_arguments, "exit_code": exit_code,
                                    "pool_peaks": os.environ.get("V7_POOL_PEAKS", "0"), "error": error,
                                    "workers": records},
                                   indent=1), encoding="utf-8", newline="\n")
    print(f"[ch5_cost_packets] {len(records)} workers -> {out_path}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
