"""
_run_v13.py — V5 dual-GPU SPH headless runner (skeleton).

v1.0 entry point. Walks the V5 stack end-to-end:

    1. Build 2 V5 VulkanContext (device_indices=[0, 1])
    2. Build 2 SphSimulatorV13 with V1-equivalent test case (slab partition)
    3. Build DualGpuOrchestratorV13
    4. Bootstrap + run_until(max_steps)
    5. Print instrumentation summary; readback alive_count for sanity

Renderer / GLFW path lives in a separate `_run_v13_viewer.py` (Phase 5+).

Usage (run from repo root):
    .venv/Scripts/python.exe experiment/v13/_run_v13.py
"""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main() -> None:
    # Phase 2-4 fills in the actual wiring. Phase 1 just verifies imports work.
    from experiment.v13.utils.simulator_v13 import SphSimulatorV13
    from experiment.v13.utils.transport_v13 import GhostMigrationWorker
    from experiment.v13.utils.orchestrator_v13 import DualGpuOrchestratorV13

    _ = (SphSimulatorV13, GhostMigrationWorker, DualGpuOrchestratorV13)
    print("[run_v13] Phase 1 skeleton imports OK; runtime not implemented yet.")


if __name__ == "__main__":
    main()
