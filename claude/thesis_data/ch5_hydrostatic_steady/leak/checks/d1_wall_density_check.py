"""th552: short checks of the diagnostic switches (D1 V7_ADAMI_WALL_DENSITY=eos: every wall's stored density equals
rho0 (1 + p_w / B)^(1 / gamma) of its stored pressure; default: rho0) on the 30-degree 250^2 adami box, 300 steps."""
import json, os, sys
import numpy as np
sys.path.insert(0, r"C:\Users\cchen\PycharmProjects\vulkan-demo-wall-crossing-th552run")
from experiment.v7.utils.case_loader_v7 import load_case_v7
from experiment.wall_crossing.th552_hydrostatic import run_slab, StopRun
case = load_case_v7(r"C:\Users\cchen\PycharmProjects\vulkan-demo-wall-crossing-th552run\cases\wall_crossing\hydrostatic_2d_n250_g30_adami\case.yaml")
kinds = np.asarray([m.kind for m in case.materials])
wall_material = next(m for m in case.materials if m.kind != 0)
result = {}
def check(step, sims, slabs):
    sim, slab = sims[0], slabs[0]
    raw = sim.readback_buffers_batch(["position_voxel_id", "velocity_mass", "density_pressure", "material", "wall_dummy_velocity"], density="stored")
    cap = slab.capacities.total_pool_capacity()
    pos = np.frombuffer(raw["position_voxel_id"], np.float32)[:cap*4].reshape(cap, 4)
    dp = np.frombuffer(raw["density_pressure"], np.float32)[:cap*2].reshape(cap, 2).astype(np.float64)
    mat = np.frombuffer(raw["material"], np.uint32)[:cap]
    vel = np.frombuffer(raw["velocity_mass"], np.float32)[:cap*4].reshape(cap, 4)
    alive = (vel[:, 3] > 0) & (pos[:, 3] > 0.5)
    wall = alive & (kinds[np.minimum(mat, kinds.size-1)] != 0)
    rho = dp[wall, 0] + sim.stored_density_offset(); p = dp[wall, 1]
    expected = wall_material.rest_density * np.maximum(1 + p / wall_material.eos_constant, 1e-3) ** (1 / case.physics.power_parameter)
    result[step] = {"walls": int(wall.sum()), "walls_with_pressure": int((p != 0).sum()),
                    "max_abs_rho_minus_rho0": float(np.abs(rho - wall_material.rest_density).max()),
                    "max_abs_rho_minus_eos": float(np.abs(rho - expected).max()),
                    "rho_range": [float(rho.min()), float(rho.max())]}
    if step >= 300:
        raise StopRun("done")
try:
    run_slab(case, int(sys.argv[1]), None, 1000, 1000, lambda *a: None, check_steps=100, on_check=check, depth=1)
except StopRun:
    pass
print(json.dumps({"V7_ADAMI_WALL_DENSITY": os.environ.get("V7_ADAMI_WALL_DENSITY", "(default)"), "checks": result}, indent=1))
