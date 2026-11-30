"""
general_geometry_regression.py - the regression of the general geometry, phase 1 (claude/general_geometry_report.md
section 4.1): the box keeps its code path and its results bit for bit; the box written as half-spaces goes the general
path and differs by rounding (and by what the general path defines differently).

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_regression spirv --base <checkout>
    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_regression frozen --base <checkout> --device 1
    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_regression half-spaces --device 1

spirv        every SPIR-V file of experiment/v7/shaders/spv against the base checkout's: byte-identical, changed, new,
             gone; every simple / adami module must be byte-identical (the non-crossing builds).
frozen       the frozen states (logs/general_geometry/regression/box_run/state_*/checkpoints): frozen_evaluate.py
             --sort-voxel-lists --split by the base checkout twice and by this checkout twice (the fused pass and force
             once, recorded as the step records them); every output field compared bit for bit (base vs base again,
             this vs this again, base vs this).
half-spaces  the 2-D frozen state evaluated with the box case (box path) and with the box as four half-spaces
             (cases/general_geometry/cavity_2d_n250_box_half_spaces: the general path) by this checkout: rows that
             differ, the largest difference over the field's rms, all rows and the rows farther than h from the two lid
             corners (where the general path takes v_w from the crossed primitive's body, the lid, while the case files
             make the corner walls static).
Writes logs/general_geometry/regression/*.json and claude/general_geometry/tables/regression_*.md.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

# the saved states live under STATE_ROOT; the evaluations and summaries go to OUT (round 3: GENERAL_GEOMETRY_REGRESSION_OUT,
# so that a later round does not overwrite an earlier round's dumps)
STATE_ROOT = REPOSITORY_ROOT / "logs" / "general_geometry" / "regression"
OUT = REPOSITORY_ROOT / os.environ.get("GENERAL_GEOMETRY_REGRESSION_OUT", "logs/general_geometry/regression")
TABLES = REPOSITORY_ROOT / "claude" / "general_geometry" / os.environ.get("GENERAL_GEOMETRY_OUTPUT", "") / "tables"   # round2: round 2
FIELDS = ("density_rate", "acceleration", "shift", "correction_inverse", "density_gradient_kernel_sum")
STATES = {
    "n250": ("cases/lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing/case.yaml",
             "box_run/state_n250/checkpoints/c0000050000.npz"),
    "n50_3d": ("cases/cavity3d_re1000_n50_hdx4_crossing/case.yaml", "box_run/state_n50/checkpoints/c0000008000.npz"),
}
# the coverage check's states (general path): label -> (case, state under OUT)
COVERAGE_STATES = {
    "n250": ("cases/general_geometry/cavity_2d_n250_box_half_spaces/case.yaml", STATES["n250"][1]),
    "n50_3d": ("cases/general_geometry/cavity3d_n50_box_half_spaces/case.yaml", STATES["n50_3d"][1]),
    # a rotating body (spec const 140 = 1): box_run.py to t = 2 with a checkpoint every time unit
    "couette_r10": ("cases/general_geometry/taylor_couette_2d_r10/case.yaml",
                    "box_run/state_couette_r10/checkpoints/c0000002500.npz"),
    # round 4: the smooth lid's build (spec const 153 = 1) on the 250^2 state
    "n250_smooth_lid": ("cases/general_geometry/cavity_2d_n250_box_half_spaces_smooth_lid/case.yaml",
                        STATES["n250"][1]),
    # round 5: the two mixed lattices of the 30-degree cavity (lattice_fill.wall_lattice), box_run.py to t = 1 (a path
    # starting with logs/ is relative to the repository root)
    "n250_wall_parallel_fluid_cut": (
        "cases/general_geometry/cavity_2d_n250_rot30_wall_parallel_fluid_cut_smooth_lid/case.yaml",
        "logs/general_geometry/round5/regression/box_run/state_wall_parallel_fluid_cut/checkpoints/c0000033000.npz"),
    "n250_wall_cut_fluid_parallel": (
        "cases/general_geometry/cavity_2d_n250_rot30_wall_cut_fluid_parallel_smooth_lid/case.yaml",
        "logs/general_geometry/round5/regression/box_run/state_wall_cut_fluid_parallel/checkpoints/c0000033000.npz"),
}
# round 6: every lattice_fill.wall_layout fitted case, box_run.py to t ~ 1 (logs/general_geometry/round6/regression/
# states.sh)
ROUND6_STATE_ROOT = "logs/general_geometry/round6/regression/box_run/box_run"
for _label, _case, _step in (("n250_fitted", "cavity_2d_n250_rot30_walls_smooth_lid_fitted", 33000),
                             ("n250_uniform_fitted", "cavity_2d_n250_rot30_walls_fitted", 33000),
                             ("n250_uniform_x1of3_fitted", "cavity_2d_n250_rot30_walls_translated_x1of3_fitted", 33000),
                             ("n500_fitted", "cavity_2d_n500_rot30_walls_smooth_lid_fitted", 66000),
                             ("couette_r10_fitted", "taylor_couette_2d_r10_fitted", 2500),
                             ("couette_r20_fitted", "taylor_couette_2d_r20_fitted", 5000),
                             ("hexagon_fitted", "hydrostatic_2d_hexagon_fitted", 33000),
                             ("triangle_fitted", "hydrostatic_2d_triangle_fitted", 33000),
                             ("circle_fitted", "hydrostatic_2d_circle_fitted", 33000),
                             ("box_cylinder_fitted", "hydrostatic_2d_box_cylinder_fitted", 33000),
                             ("n50_3d_fitted", "cavity3d_n50_rot30_walls_fitted", 8000),
                             ("sphere_3d_fitted", "hydrostatic_3d_sphere_fitted", 8000),
                             ("couette_3d_fitted", "taylor_couette_3d_fitted", 1500)):
    COVERAGE_STATES[_label] = (f"cases/general_geometry/{_case}/case.yaml",
                               f"{ROUND6_STATE_ROOT}/state_{_label}/checkpoints/c{_step:010d}.npz")
# round 7: every new case (lattice_fill.fluid_fill standoff_scaled / flush, the N = 70 cube), box_run.py to t ~ 1
# (logs/general_geometry/round7/regression/states.sh); the round-6 labels hexagon_fitted, triangle_fitted and
# couette_3d_fitted run again on round 6's states with this round's walls (the hole fill changed them)
ROUND7_STATE_ROOT = "logs/general_geometry/round7/regression/box_run/box_run"
ROUND7_STATES = (("hexagon_scaled", "hydrostatic_2d_hexagon_fitted_scaled", 33000),
                 ("triangle_scaled", "hydrostatic_2d_triangle_fitted_scaled", 33000),
                 ("box_cylinder_scaled", "hydrostatic_2d_box_cylinder_fitted_scaled", 33000),
                 ("circle_scaled", "hydrostatic_2d_circle_fitted_scaled", 33000),
                 ("hexagon_flush", "hydrostatic_2d_hexagon_fitted_flush", 33000),
                 ("triangle_flush", "hydrostatic_2d_triangle_fitted_flush", 33000),
                 ("box_cylinder_flush", "hydrostatic_2d_box_cylinder_fitted_flush", 33000),
                 ("circle_flush", "hydrostatic_2d_circle_fitted_flush", 33000),
                 ("n250_scaled", "cavity_2d_n250_rot30_walls_smooth_lid_fitted_scaled", 33000),
                 ("n250_flush", "cavity_2d_n250_rot30_walls_smooth_lid_fitted_flush", 33000),
                 ("n500_scaled", "cavity_2d_n500_rot30_walls_smooth_lid_fitted_scaled", 66000),
                 ("n500_flush", "cavity_2d_n500_rot30_walls_smooth_lid_fitted_flush", 66000),
                 ("couette_r10_scaled", "taylor_couette_2d_r10_fitted_scaled", 2500),
                 ("couette_r20_scaled", "taylor_couette_2d_r20_fitted_scaled", 5000),
                 ("couette_r10_flush", "taylor_couette_2d_r10_fitted_flush", 2500),
                 ("couette_r20_flush", "taylor_couette_2d_r20_fitted_flush", 5000),
                 ("n50_3d_scaled", "cavity3d_n50_rot30_walls_fitted_scaled", 8000),
                 ("n50_3d_flush", "cavity3d_n50_rot30_walls_fitted_flush", 8000),
                 ("n70_3d_lattice", "cavity3d_n70_rot30_walls", 11000),
                 ("n70_3d_fitted", "cavity3d_n70_rot30_walls_fitted", 11000),
                 ("n70_3d_scaled", "cavity3d_n70_rot30_walls_fitted_scaled", 11000),
                 ("n70_3d_flush", "cavity3d_n70_rot30_walls_fitted_flush", 11000),
                 ("n70_3d_box", "cavity3d_n70_box_half_spaces", 11000),
                 ("couette_3d_scaled", "taylor_couette_3d_fitted_scaled", 1500),
                 ("couette_3d_flush", "taylor_couette_3d_fitted_flush", 1500))
for _label, _case, _step in ROUND7_STATES:
    COVERAGE_STATES[_label] = (f"cases/general_geometry/{_case}/case.yaml",
                               f"{ROUND7_STATE_ROOT}/state_{_label}/checkpoints/c{_step:010d}.npz")
# round 8: every new case (lattice_fill.fluid_relax on, the N = 100 cube), box_run.py to t ~ 1
# (logs/general_geometry/round8/regression/states.sh)
ROUND8_STATE_ROOT = "logs/general_geometry/round8/regression/box_run/box_run"
ROUND8_STATES = (("hexagon_relax", "hydrostatic_2d_hexagon_fitted_flush_relax", 33000),
                 ("triangle_relax", "hydrostatic_2d_triangle_fitted_flush_relax", 33000),
                 ("box_cylinder_relax", "hydrostatic_2d_box_cylinder_fitted_flush_relax", 33000),
                 ("circle_relax", "hydrostatic_2d_circle_fitted_flush_relax", 33000),
                 ("n250_relax", "cavity_2d_n250_rot30_walls_smooth_lid_fitted_flush_relax", 33000),
                 ("n500_relax", "cavity_2d_n500_rot30_walls_smooth_lid_fitted_flush_relax", 66000),
                 ("couette_r10_relax", "taylor_couette_2d_r10_fitted_flush_relax", 2500),
                 ("couette_r20_relax", "taylor_couette_2d_r20_fitted_flush_relax", 5000),
                 ("n50_3d_relax", "cavity3d_n50_rot30_walls_fitted_flush_relax", 8000),
                 ("n70_3d_relax", "cavity3d_n70_rot30_walls_fitted_flush_relax", 11000),
                 ("couette_3d_relax", "taylor_couette_3d_fitted_flush_relax", 1500),
                 ("n100_3d_lattice", "cavity3d_n100_rot30_walls", 4000),
                 ("n100_3d_fitted", "cavity3d_n100_rot30_walls_fitted", 4000),
                 ("n100_3d_flush", "cavity3d_n100_rot30_walls_fitted_flush", 4000),
                 ("n100_3d_relax", "cavity3d_n100_rot30_walls_fitted_flush_relax", 4000))
for _label, _case, _step in ROUND8_STATES:
    COVERAGE_STATES[_label] = (f"cases/general_geometry/{_case}/case.yaml",
                               f"{ROUND8_STATE_ROOT}/state_{_label}/checkpoints/c{_step:010d}.npz")
# round 9: one case per row of the default rule (the cases that write none of wall_layout / fluid_fill / fluid_relax),
# box_run.py to t ~ 1 (logs/general_geometry/round9/regression/regression.sh, free_surface.sh)
ROUND9_STATE_ROOT = "logs/general_geometry/round9/regression/box_run/box_run"
ROUND9_STATES = (("hexagon_default", "hydrostatic_2d_hexagon_default", 33000),             # rule 1
                 ("n50_3d_default", "cavity3d_n50_rot30_walls_default", 8000),             # rule 2
                 ("sphere_3d_default", "hydrostatic_3d_sphere_default", 8000),             # rule 2, curved only
                 ("couette_3d_default", "taylor_couette_3d_default", 1500))                # rule 3
# rule 4 (hydrostatic_2d_hexagon_free_surface) has no state: the free surface loses particles before box_run's first
# checkpoint (step 1000, a defrag boundary), and box_run writes no checkpoint after a loss (R9.5)
# phase 2, round 1 (claude/general_geometry_phase2_report.md 第一轮): every new case (wall_layout layered, both
# layer_corner values; the crossing free-surface boxes), box_run.py to t ~ 1 (N = 100: 0.24)
# (logs/geometry_p2/round1/regression/states.sh)
PHASE2_ROUND1_STATE_ROOT = "logs/geometry_p2/round1/regression/box_run/box_run"
PHASE2_ROUND1_SOURCES = (("n250_box", "cavity_2d_n250_box_lattice", 33000),
                         ("n250_uniform", "cavity_2d_n250_rot30_walls", 33000),
                         ("n250_uniform_x1of3", "cavity_2d_n250_rot30_walls_translated_x1of3", 33000),
                         ("n250_smooth", "cavity_2d_n250_rot30_walls_smooth_lid", 33000),
                         ("n500_smooth", "cavity_2d_n500_rot30_walls_smooth_lid", 66000),
                         ("hexagon", "hydrostatic_2d_hexagon", 33000),
                         ("triangle", "hydrostatic_2d_triangle", 33000),
                         ("circle", "hydrostatic_2d_circle", 33000),
                         ("box_cylinder", "hydrostatic_2d_box_cylinder", 33000),
                         ("couette_r10", "taylor_couette_2d_r10", 2500),
                         ("couette_r20", "taylor_couette_2d_r20", 5000),
                         ("n50_3d", "cavity3d_n50_rot30_walls", 8000),
                         ("n70_3d", "cavity3d_n70_rot30_walls", 11000),
                         ("n100_3d", "cavity3d_n100_rot30_walls", 4000),
                         ("couette_3d", "taylor_couette_3d", 1500))
PHASE2_ROUND1_STATES = tuple((f"p2_{label}_{corner}", f"{case}_layered_{corner}", step)
                             for label, case, step in PHASE2_ROUND1_SOURCES for corner in ("sharp", "round"))
PHASE2_ROUND1_STATES += (("p2_free_surface_crossing", "free_surface_box_crossing", 33000),
                         ("p2_free_surface_half_spaces", "free_surface_box_half_spaces", 33000))
for _label, _case, _step in PHASE2_ROUND1_STATES:
    COVERAGE_STATES[_label] = (f"cases/general_geometry/{_case}/case.yaml",
                               f"{PHASE2_ROUND1_STATE_ROOT}/state_{_label}/checkpoints/c{_step:010d}.npz")
# phase 2, round 2 (claude/general_geometry_phase2_report.md 第二轮, 5.5): the new cases (the 2 x 2 control, the 500^2
# pair, the count correction, the acute default), box_run.py to t ~ 1 (logs/geometry_p2/round2/regression/states.sh)
PHASE2_ROUND2_STATE_ROOT = "logs/geometry_p2/round2/regression/box_run/box_run"
PHASE2_ROUND2_STATES = (("p2r2_fitted_flush_relax", "cavity_2d_n250_rot30_walls_fitted_flush_relax", 33000),
                        ("p2r2_fitted_flush_relax_x1of3",
                         "cavity_2d_n250_rot30_walls_translated_x1of3_fitted_flush_relax", 33000),
                        ("p2r2_layered_standoff", "cavity_2d_n250_rot30_walls_layered_round_standoff", 33000),
                        ("p2r2_layered_standoff_x1of3",
                         "cavity_2d_n250_rot30_walls_translated_x1of3_layered_round_standoff", 33000),
                        ("p2r2_n500_uniform_round", "cavity_2d_n500_rot30_walls_layered_round", 66000),
                        ("p2r2_n500_uniform_x1of3_round", "cavity_2d_n500_rot30_walls_translated_x1of3_layered_round",
                         66000),
                        ("p2r2_box_cylinder_counted", "hydrostatic_2d_box_cylinder_layered_round_counted", 33000),
                        ("p2r2_triangle_default", "hydrostatic_2d_triangle_default", 33000))
for _label, _case, _step in PHASE2_ROUND2_STATES:
    COVERAGE_STATES[_label] = (f"cases/general_geometry/{_case}/case.yaml",
                               f"{PHASE2_ROUND2_STATE_ROOT}/state_{_label}/checkpoints/c{_step:010d}.npz")
# phase 2, round 3 (第三轮, 4.3 item 4): every new case of the round (the poisson variants, the 45-degree geometries,
# the 45-degree cavity with the old seeding), box_run.py to t ~ 1 (N = 100: 0.24)
# (logs/geometry_p2/round3/regression/states.sh)
PHASE2_ROUND3_STATE_ROOT = "logs/geometry_p2/round3/regression/box_run/box_run"
PHASE2_ROUND3_STATES = tuple(
    (f"p2r3_{label}", case, step) for label, case, step in (
        ("n250_box_poisson", "cavity_2d_n250_box_lattice_layered_poisson", 33000),
        ("n250_rot30_poisson", "cavity_2d_n250_rot30_walls_layered_poisson", 33000),
        ("n250_rot30_x1of3_poisson", "cavity_2d_n250_rot30_walls_translated_x1of3_layered_poisson", 33000),
        ("n250_rot30_smooth_poisson", "cavity_2d_n250_rot30_walls_smooth_lid_layered_poisson", 33000),
        ("n250_rot45", "cavity_2d_n250_rot45_walls", 33000),
        ("n250_rot45_smooth", "cavity_2d_n250_rot45_walls_smooth_lid", 33000),
        ("n250_rot45_round", "cavity_2d_n250_rot45_walls_layered_round", 33000),
        ("n250_rot45_poisson", "cavity_2d_n250_rot45_walls_layered_poisson", 33000),
        ("n250_rot45_smooth_poisson", "cavity_2d_n250_rot45_walls_smooth_lid_layered_poisson", 33000),
        ("hexagon_poisson", "hydrostatic_2d_hexagon_layered_poisson", 33000),
        ("triangle_poisson", "hydrostatic_2d_triangle_layered_poisson", 33000),
        ("circle_poisson", "hydrostatic_2d_circle_layered_poisson", 33000),
        ("box_cylinder_poisson", "hydrostatic_2d_box_cylinder_layered_poisson", 33000),
        ("couette_r10_poisson", "taylor_couette_2d_r10_layered_poisson", 2500),
        ("couette_r20_poisson", "taylor_couette_2d_r20_layered_poisson", 5000),
        ("n50_3d_rot30_poisson", "cavity3d_n50_rot30_walls_layered_poisson", 8000),
        ("n50_3d_rot45", "cavity3d_n50_rot45_walls", 8000),
        ("n50_3d_rot45_poisson", "cavity3d_n50_rot45_walls_layered_poisson", 8000),
        ("n100_3d_poisson", "cavity3d_n100_rot30_walls_layered_poisson", 4000),
        ("couette_3d_poisson", "taylor_couette_3d_layered_poisson", 1500)))
for _label, _case, _step in PHASE2_ROUND3_STATES:
    COVERAGE_STATES[_label] = (f"cases/general_geometry/{_case}/case.yaml",
                               f"{PHASE2_ROUND3_STATE_ROOT}/state_{_label}/checkpoints/c{_step:010d}.npz")
# phase 2, round 4 (第四轮, 4.3 item 4): every new case of the round (2-D structured, 3-D poisson relaxed per layer),
# box_run.py to t ~ 1 (logs/geometry_p2/round4/regression/states.sh)
PHASE2_ROUND4_STATE_ROOT = "logs/geometry_p2/round4/regression/box_run/box_run"
PHASE2_ROUND4_STATES = tuple(
    (f"p2r4_{label}", case, step) for label, case, step in (
        ("n250_rot30_structured", "cavity_2d_n250_rot30_walls_layered_structured", 33000),
        ("n250_rot30_x1of3_structured", "cavity_2d_n250_rot30_walls_translated_x1of3_layered_structured", 33000),
        ("n250_rot30_smooth_structured", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured", 33000),
        ("n250_rot45_structured", "cavity_2d_n250_rot45_walls_layered_structured", 33000),
        ("n250_rot45_smooth_structured", "cavity_2d_n250_rot45_walls_smooth_lid_layered_structured", 33000),
        ("hexagon_structured", "hydrostatic_2d_hexagon_layered_structured", 33000),
        ("circle_structured", "hydrostatic_2d_circle_layered_structured", 33000),
        ("box_cylinder_structured", "hydrostatic_2d_box_cylinder_layered_structured", 33000),
        ("couette_r10_structured", "taylor_couette_2d_r10_layered_structured", 2500),
        ("n50_3d_rot30_per_layer", "cavity3d_n50_rot30_walls_layered_poisson_per_layer", 8000),
        ("n50_3d_rot45_per_layer", "cavity3d_n50_rot45_walls_layered_poisson_per_layer", 8000),
        ("couette_3d_per_layer", "taylor_couette_3d_layered_poisson_per_layer", 1500),
        ("couette_3d_rule6", "taylor_couette_3d_default_rule6", 1500)))    # section 5: the new rule 6
for _label, _case, _step in PHASE2_ROUND4_STATES:
    COVERAGE_STATES[_label] = (f"cases/general_geometry/{_case}/case.yaml",
                               f"{PHASE2_ROUND4_STATE_ROOT}/state_{_label}/checkpoints/c{_step:010d}.npz")
# phase 2, round 5 (第五轮, section 4 item 4): every new case of the round, box_run.py to t ~ 1
# (logs/geometry_p2/round5/regression/states.sh); the PST variants of the old-style box live in cases/
PHASE2_ROUND5_STATE_ROOT = "logs/geometry_p2/round5/regression/box_run/box_run"
PHASE2_ROUND5_STATES = tuple(
    (f"p2r5_{label}", case, step) for label, case, step in (
        ("hexagon_rule7", "general_geometry/hydrostatic_2d_hexagon_default_rule7", 33000),
        # the lattice control blows up at t ~ 0.7 (2.3): its state at t = 0.48
        ("prism_lattice", "general_geometry/hydrostatic_3d_hexagonal_prism", 4000),
        ("prism_rule6", "general_geometry/hydrostatic_3d_hexagonal_prism_default", 8000),
        ("prism_fitted", "general_geometry/hydrostatic_3d_hexagonal_prism_fitted_flush_relax", 8000),
        ("square30_fitted", "general_geometry/hydrostatic_2d_square30_fitted_flush_relax", 33000),
        ("box_fitted", "general_geometry/hydrostatic_2d_box_half_spaces_fitted_flush_relax", 33000),
        ("couette_r10_cfl0p075", "general_geometry/taylor_couette_2d_r10_fitted_flush_relax_cfl0p075", 5000),
        ("couette_r20_cfl0p075", "general_geometry/taylor_couette_2d_r20_fitted_flush_relax_cfl0p075", 10000),
        ("couette_r40_cfl0p075", "general_geometry/taylor_couette_2d_r40_fitted_flush_relax_cfl0p075", 20000),
        ("n250_pst0p05", "lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing_pst0p05", 33000),
        ("n250_pst0p02", "lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing_pst0p02", 33000),
        # pst_main 0.01 loses its particles by t = 0.18 here and overflows a voxel at t = 0.39 on the remote (thesis
        # check 3.9): its state at t = 0.09
        ("n250_pst0p01", "lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing_pst0p01", 3000)))
for _label, _case, _step in PHASE2_ROUND5_STATES:
    COVERAGE_STATES[_label] = (f"cases/{_case}/case.yaml",
                               f"{PHASE2_ROUND5_STATE_ROOT}/state_{_label}/checkpoints/c{_step:010d}.npz")
# phase 2, round 6 (第六轮, section 4 item 4): every new case of the round (triangle meshes: the mesh regions, the
# texture copies of analytic cases, and their analytic references), box_run.py to t ~ 1 or ~ 0.5
# (logs/geometry_p2/round6/regression/states.sh); the state is the run's newest checkpoint
PHASE2_ROUND6_STATE_ROOT = "logs/geometry_p2/round6/regression/box_run/box_run"
PHASE2_ROUND6_CASES = (
    "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_level2",
    "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_level3",
    "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_level3_texel_half",
    "cavity_2d_n250_rot30_walls_smooth_lid_mesh", "hydrostatic_2d_hexagon_mesh",
    "taylor_couette_2d_r5_layered_structured", "taylor_couette_2d_r20_layered_structured",
    "taylor_couette_2d_r5_layered_structured_cfl0p075", "taylor_couette_2d_r5_layered_structured_cfl0p075_sdf_level2",
    "taylor_couette_2d_r5_layered_structured_cfl0p075_sdf_level3",
    "taylor_couette_2d_r10_layered_structured_cfl0p075", "taylor_couette_2d_r10_layered_structured_cfl0p075_sdf_level2",
    "taylor_couette_2d_r10_layered_structured_cfl0p075_sdf_level3", "taylor_couette_2d_r10_mesh",
    "taylor_couette_2d_r20_layered_structured_cfl0p075", "taylor_couette_2d_r20_layered_structured_cfl0p075_sdf_level2",
    "taylor_couette_2d_r20_layered_structured_cfl0p075_sdf_level3",
    "taylor_couette_2d_r10_fitted_flush_relax_cfl0p0375", "taylor_couette_2d_r20_fitted_flush_relax_cfl0p0375",
    "hydrostatic_3d_sphere_layered_poisson_per_layer", "hydrostatic_3d_sphere_layered_poisson_per_layer_sdf_level2",
    "hydrostatic_3d_sphere_layered_poisson_per_layer_sdf_level3",
    "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_level2",
    "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_level3", "cavity3d_n50_rot30_walls_mesh",
    "taylor_couette_3d_layered_poisson_per_layer_sdf_level2", "taylor_couette_3d_layered_poisson_per_layer_sdf_level3",
    "taylor_couette_3d_layered_poisson_per_layer_sdf_all", "taylor_couette_3d_mesh",
    "cavity3d_n100_rot30_walls_layered_poisson_sdf_level2", "cavity3d_n100_rot30_walls_layered_poisson_sdf_level3",
    "cavity3d_n100_rot30_walls_layered_poisson_sdf_all", "hydrostatic_3d_torus_mesh",
    # the added diagnostic copies (7a5534f): level 3 for every pair
    "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_all",
    "taylor_couette_2d_r5_layered_structured_cfl0p075_sdf_all", "taylor_couette_2d_r10_layered_structured_cfl0p075_sdf_all",
    "taylor_couette_2d_r20_layered_structured_cfl0p075_sdf_all",
    "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_all",
    # the wall-volume experiment (4652661): switches A (wall_volume local), B (wall_shift_volume wall), both
    "hydrostatic_2d_hexagon_layered_structured_wall_volume_a", "hydrostatic_2d_hexagon_layered_structured_wall_volume_b",
    "hydrostatic_2d_hexagon_layered_structured_wall_volume_ab", "taylor_couette_2d_r10_layered_structured_wall_volume_ab")
PHASE2_ROUND6_STATES = tuple((f"p2r6_{_case}", _case) for _case in PHASE2_ROUND6_CASES)
for _label, _case in PHASE2_ROUND6_STATES:
    _checkpoints = sorted((REPOSITORY_ROOT / PHASE2_ROUND6_STATE_ROOT / f"state_{_label}" / "checkpoints").glob("c*.npz"))
    COVERAGE_STATES[_label] = (f"cases/general_geometry/{_case}/case.yaml",
                               f"{PHASE2_ROUND6_STATE_ROOT}/state_{_label}/checkpoints/"
                               + (_checkpoints[-1].name if _checkpoints else "none.npz"))
# phase 2, round 7 (第七轮, section 5): every new case of the round (the crossing from distances and normals on the
# A layer's cases, the two rotor cases, the one-formula and half-texel copies, the local wall volume's cases), box_run.py
# to t ~ 1 or ~ 0.5 (logs/geometry_p2/round7/regression/states.sh); the state is the run's newest checkpoint. The two
# 3-D cases whose local wall volume comes from the seeding's candidates (*_wall_volume_ab of the cube, of the prism and
# of the cylinders with end plates) lose their particles before any checkpoint and have no state.
PHASE2_ROUND7_STATE_ROOT = "logs/geometry_p2/round7/regression/box_run/box_run"
PHASE2_ROUND7_CASES = (
    "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_normals",
    "taylor_couette_2d_r5_layered_structured_cfl0p075_sdf_normals",
    "taylor_couette_2d_r10_layered_structured_cfl0p075_sdf_normals",
    "taylor_couette_2d_r20_layered_structured_cfl0p075_sdf_normals",
    "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_normals",
    "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_hermite",
    "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_planes",
    "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_normals_texel_half",
    "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_normals_texel_quarter",
    "hydrostatic_3d_sphere_layered_poisson_per_layer_sdf_normals",
    "rotating_cylinder_2d_box_layered_structured", "rotating_cylinder_2d_box_layered_structured_sdf_normals",
    "rotating_sphere_3d_box_layered_poisson_per_layer", "rotating_sphere_3d_box_layered_poisson_per_layer_sdf_normals",
    "rotating_sphere_3d_box_layered_poisson_per_layer_sdf_normals_texel_half",
    "cavity3d_n100_rot30_walls_layered_poisson_sdf_normals", "taylor_couette_3d_layered_poisson_per_layer_sdf_normals",
    # section 3: the local wall volume
    "hydrostatic_2d_box_cylinder_layered_structured_wall_volume_ab",
    "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_wall_volume_ab",
    "hydrostatic_2d_hexagon_mesh_normals", "hydrostatic_2d_hexagon_mesh_normals_wall_volume_ab",
    "hydrostatic_3d_hexagonal_prism_default_wall_volume_ab_s4", "hydrostatic_3d_hexagonal_prism_default_wall_volume_ab_s8",
    "cavity3d_n50_rot30_walls_layered_poisson_per_layer_wall_volume_ab_s8",
    "taylor_couette_3d_layered_poisson_per_layer_wall_volume_ab_s8")
PHASE2_ROUND7_NO_STATE = ("cavity3d_n50_rot30_walls_layered_poisson_per_layer_wall_volume_ab",
                          "hydrostatic_3d_hexagonal_prism_default_wall_volume_ab",
                          "taylor_couette_3d_layered_poisson_per_layer_wall_volume_ab")
PHASE2_ROUND7_STATES = tuple((f"p2r7_{_case}", _case) for _case in PHASE2_ROUND7_CASES)
for _label, _case in PHASE2_ROUND7_STATES:
    _checkpoints = sorted((REPOSITORY_ROOT / PHASE2_ROUND7_STATE_ROOT / f"state_{_label}" / "checkpoints").glob("c*.npz"))
    COVERAGE_STATES[_label] = (f"cases/general_geometry/{_case}/case.yaml",
                               f"{PHASE2_ROUND7_STATE_ROOT}/state_{_label}/checkpoints/"
                               + (_checkpoints[-1].name if _checkpoints else "none.npz"))
# phase 2, round 8 (第八轮, section 7): every new case of the round (the unified crossing on the A layer's cases, the
# cost table's and the device check's; the added Taylor-Couette diagnostics; the local wall volume from dx / 16 and
# dx / 32 area samples), box_run.py to t ~ 1 (logs/geometry_p2/round8/regression/states.sh); the state is the run's
# newest checkpoint.
PHASE2_ROUND8_STATE_ROOT = "logs/geometry_p2/round8/regression/box_run/box_run"
PHASE2_ROUND8_CASES = (
    "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_unified",
    "taylor_couette_2d_r5_layered_structured_cfl0p075_sdf_unified",
    "taylor_couette_2d_r10_layered_structured_cfl0p075_sdf_unified",
    "taylor_couette_2d_r20_layered_structured_cfl0p075_sdf_unified",
    "taylor_couette_2d_r10_layered_structured_sdf_unified", "taylor_couette_2d_r10_layered_structured_sdf_unified_exact",
    "taylor_couette_2d_r10_layered_structured_sdf_normals",
    "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_unified",
    "hydrostatic_3d_sphere_layered_poisson_per_layer_sdf_unified",
    "rotating_cylinder_2d_box_layered_structured_sdf_unified",
    "rotating_sphere_3d_box_layered_poisson_per_layer_sdf_unified",
    "rotating_sphere_3d_box_layered_poisson_per_layer_sdf_unified_fine",
    "rotating_sphere_3d_box_layered_poisson_per_layer_sdf_unified_exact",
    "cavity3d_n100_rot30_walls_layered_poisson_sdf_unified", "taylor_couette_3d_layered_poisson_per_layer_sdf_unified",
    # section 5: the local wall volume from denser area samples
    "cavity3d_n50_rot30_walls_layered_poisson_per_layer_wall_volume_ab_s16",
    "cavity3d_n50_rot30_walls_layered_poisson_per_layer_wall_volume_ab_s32",
    "hydrostatic_3d_hexagonal_prism_default_wall_volume_ab_s32")
PHASE2_ROUND8_STATES = tuple((f"p2r8_{_case}", _case) for _case in PHASE2_ROUND8_CASES)
for _label, _case in PHASE2_ROUND8_STATES:
    _checkpoints = sorted((REPOSITORY_ROOT / PHASE2_ROUND8_STATE_ROOT / f"state_{_label}" / "checkpoints").glob("c*.npz"))
    COVERAGE_STATES[_label] = (f"cases/general_geometry/{_case}/case.yaml",
                               f"{PHASE2_ROUND8_STATE_ROOT}/state_{_label}/checkpoints/"
                               + (_checkpoints[-1].name if _checkpoints else "none.npz"))
for _label, _case, _step in ROUND9_STATES:
    COVERAGE_STATES[_label] = (f"cases/general_geometry/{_case}/case.yaml",
                               f"{ROUND9_STATE_ROOT}/state_{_label}/checkpoints/c{_step:010d}.npz")
HALF_SPACE_CASES = {
    # label: (the general-path case, the box half-width, the kernel support h)
    "n250": ("cases/general_geometry/cavity_2d_n250_box_half_spaces/case.yaml", 0.502, 0.02),
    "n50_3d": ("cases/general_geometry/cavity3d_n50_box_half_spaces/case.yaml", 0.51, 0.08),
}
PYTHON = sys.executable


def environment() -> dict:
    values = dict(os.environ)
    values.update({"OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"})
    return values


def evaluate(repo: pathlib.Path, case: str, state: pathlib.Path, device: int, out: pathlib.Path,
             fluid_inverse: bool = False, split: bool = True, fused_only: bool = False, environment_extra=None) -> None:
    command = ([PYTHON, str(REPOSITORY_ROOT / "experiment" / "wall_crossing" / "frozen_evaluate.py"), "--repo",
                str(repo), "--case", str((REPOSITORY_ROOT / case).resolve()), "--state", str(state), "--device",
                str(device), "--out", str(out), "--sort-voxel-lists"] + (["--split"] if split else [])
               + (["--fluid-inverse"] if fluid_inverse else []) + (["--fused-only"] if fused_only else []))
    if environment_extra:
        result = subprocess.run(command, env={**environment(), **environment_extra}, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        if result.returncode != 0 or not out.exists():
            raise RuntimeError(f"frozen_evaluate {repo.name} {case}: exit {result.returncode}\n{result.stdout[-3000:]}\n"
                               f"{result.stderr[-3000:]}")
        return
    result = subprocess.run(command, env=environment(), capture_output=True, text=True, encoding="utf-8",
                            errors="replace")
    if result.returncode != 0 or not out.exists():
        raise RuntimeError(f"frozen_evaluate {repo.name} {case}: exit {result.returncode}\n{result.stdout[-3000:]}\n"
                           f"{result.stderr[-3000:]}")
    print(f"[regression] {(result.stdout.strip().splitlines() or [''])[-1]}", flush=True)


def compare(first: dict, second: dict, rows=None) -> dict:
    result = {}
    for field in FIELDS:
        a, b = np.asarray(first[field]), np.asarray(second[field])
        if rows is not None:
            a, b = a[rows], b[rows]
        if a.dtype == np.float32:
            differs = (a.view(np.uint32) != b.view(np.uint32)).reshape(a.shape[0], -1)
        else:
            differs = (a != b).reshape(a.shape[0], -1)
        difference = np.abs(a.astype(np.float64) - b.astype(np.float64)).reshape(a.shape[0], -1)
        scale = float(np.sqrt(np.mean(np.asarray(first[field], dtype=np.float64) ** 2))) or 1.0
        result[field] = {"rows": int(differs.any(axis=1).sum()), "of": int(a.shape[0]),
                         "largest": float(difference.max()) if difference.size else 0.0,
                         "largest_over_rms": float(difference.max() / scale) if difference.size else 0.0,
                         "rms": scale}
    return result


def cell(entry: dict) -> str:
    if entry["rows"] == 0:
        return "逐位相同"
    return f"{entry['rows']:,} / {entry['of']:,} 行；最大差 {entry['largest_over_rms']:.1e} 均方根"


def spirv(arguments) -> int:
    base = pathlib.Path(arguments.base).resolve() / "experiment" / "v7" / "shaders" / "spv"
    this = REPOSITORY_ROOT / "experiment" / "v7" / "shaders" / "spv"
    names = sorted({path.name for path in base.glob("*.spv")} | {path.name for path in this.glob("*.spv")})
    result = {"identical": [], "changed": [], "new": [], "gone": []}
    for name in names:
        old, new = base / name, this / name
        if not old.exists():
            result["new"].append(name)
        elif not new.exists():
            result["gone"].append(name)
        elif old.read_bytes() == new.read_bytes():
            result["identical"].append(name)
        else:
            result["changed"].append(name)
    crossing_changed = [name for name in result["changed"] if "wall_crossing" in name]
    other_changed = [name for name in result["changed"] if "wall_crossing" not in name]
    summary = {key: len(value) for key, value in result.items()}
    summary.update({"changed_crossing": len(crossing_changed), "changed_other": other_changed,
                    "identical_non_crossing": len([name for name in result["identical"] if "wall_crossing" not in name]),
                    "files": result})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "spirv.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "files"}, indent=1))
    return 0 if not other_changed and not result["gone"] else 1


def frozen(arguments) -> int:
    base = pathlib.Path(arguments.base).resolve()
    out = OUT / "frozen"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    lines = ["| 冻结状态 | 比较 | " + " | ".join(FIELDS) + " |", "|---|---|" + "---|" * len(FIELDS)]
    for label in arguments.labels.split(","):
        case, state = STATES[label]
        state_path = STATE_ROOT / state
        paths = {}
        for build, repo in (("base", base), ("base_again", base), ("this", REPOSITORY_ROOT),
                            ("this_again", REPOSITORY_ROOT)):
            paths[build] = out / f"{label}_{build}.npz"
            evaluate(repo, case, state_path, arguments.device, paths[build])
        loaded = {build: dict(np.load(path)) for build, path in paths.items()}
        summary[label] = {}
        for name, (first, second) in (("base vs base_again", ("base", "base_again")),
                                      ("this vs this_again", ("this", "this_again")),
                                      ("base vs this", ("base", "this"))):
            entry = compare(loaded[first], loaded[second])
            summary[label][name] = entry
            lines.append(f"| {label} | {name} | " + " | ".join(cell(entry[field]) for field in FIELDS) + " |")
    (OUT / "frozen.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "regression_frozen.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    identical = all(entry["rows"] == 0 for label in summary for entry in summary[label]["base vs this"].values())
    return 0 if identical else 1


# round 2 (sections 6 and 8): frozen states of the general path, a base build against this one. label -> (case, state;
# a state path relative to OUT, or to the repository root when it starts with logs/)
GENERAL_STATES = {
    "n250_half_spaces": ("cases/general_geometry/cavity_2d_n250_box_half_spaces/case.yaml", STATES["n250"][1]),
    "rot30_walls": ("cases/general_geometry/cavity_2d_n250_rot30_walls/case.yaml",
                    "logs/general_geometry/cavity/cavity/rot30_walls_fix_r2/checkpoints/c0003024000.npz"),
    "triangle": ("cases/general_geometry/hydrostatic_2d_triangle/case.yaml",
                 "logs/general_geometry/guard/box_run/hydrostatic_2d_triangle/checkpoints/c0000068000.npz"),
    "couette_r10": COVERAGE_STATES["couette_r10"],
    "n50_3d_half_spaces": ("cases/general_geometry/cavity3d_n50_box_half_spaces/case.yaml", STATES["n50_3d"][1]),
}


def general(arguments) -> int:
    """Round 2: the general path on frozen states (GENERAL_STATES), the build of --base against this one, each twice
    (split dispatch, the step's pipelines; fused pass + force): the five outputs bitwise."""
    base = pathlib.Path(arguments.base).resolve()
    out = OUT / "general"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    lines = ["| 冻结状态（一般路径） | 比较 | " + " | ".join(FIELDS) + " |", "|---|---|" + "---|" * len(FIELDS)]
    for label in arguments.labels.split(","):
        case, state = GENERAL_STATES[label]
        state_path = (REPOSITORY_ROOT / state) if state.startswith("logs/") else (STATE_ROOT / state)
        paths = {}
        for build, repo in (("base", base), ("base_again", base), ("this", REPOSITORY_ROOT),
                            ("this_again", REPOSITORY_ROOT)):
            paths[build] = out / f"{label}_{build}.npz"
            evaluate(repo, case, state_path, arguments.device, paths[build], fluid_inverse=True)
        loaded = {build: dict(np.load(path)) for build, path in paths.items()}
        summary[label] = {}
        for name, (first, second) in (("base vs base_again", ("base", "base_again")),
                                      ("this vs this_again", ("this", "this_again")),
                                      ("base vs this", ("base", "this"))):
            entry = compare(loaded[first], loaded[second])
            summary[label][name] = entry
            lines.append(f"| {label} | {name} | " + " | ".join(cell(entry[field]) for field in FIELDS) + " |")
    (OUT / f"general_{arguments.tag}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"regression_general_{arguments.tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8",
                                                                   newline="\n")
    print("\n".join(lines))
    identical = all(entry["rows"] == 0 for label in summary for entry in summary[label]["base vs this"].values())
    return 0 if identical else 1


def lid_edge_distance(positions: np.ndarray, half_width: float, dimension: int) -> np.ndarray:
    """The distance of each (inside) row to the lid's edges: the two lid corners (+-a, a) in 2-D, the four lid edges
    y = a, |x| = a and y = a, |z| = a in 3-D (the lid is the plane y = a of the box [-a, a]^D)."""
    above = positions[:, 1] - half_width
    if dimension == 2:
        return np.hypot(np.abs(positions[:, 0]) - half_width, above)
    return np.minimum(np.hypot(np.abs(positions[:, 0]) - half_width, above),
                      np.hypot(np.abs(positions[:, 2]) - half_width, above))


def half_spaces(arguments) -> int:
    out = OUT / "frozen"
    out.mkdir(parents=True, exist_ok=True)
    label = arguments.label
    case, state = STATES[label]
    general_case, half_width, support = HALF_SPACE_CASES[label]
    dimension = 3 if label.endswith("_3d") else 2
    state_path = STATE_ROOT / state
    box_path, general_path = out / f"{label}_this_box.npz", out / f"{label}_this_half_spaces.npz"
    evaluate(REPOSITORY_ROOT, case, state_path, arguments.device, box_path)
    evaluate(REPOSITORY_ROOT, general_case, state_path, arguments.device, general_path, fluid_inverse=True)
    box, general = dict(np.load(box_path)), dict(np.load(general_path))
    positions = box["positions"].astype(np.float64)
    away = lid_edge_distance(positions, half_width, dimension) >= support
    summary = {"all rows": compare(box, general), "rows >= h from the lid edges": compare(box, general, away),
               "rows < h from the lid edges": compare(box, general, ~away),
               "rows < h from the lid edges (count)": int((~away).sum())}
    lines = ["| 行 | " + " | ".join(FIELDS) + " |", "|---|" + "---|" * len(FIELDS)]
    for name in ("all rows", "rows >= h from the lid edges", "rows < h from the lid edges"):
        lines.append(f"| {name} | " + " | ".join(cell(summary[name][field]) for field in FIELDS) + " |")
    suffix = "" if label == "n250" else f"_{label}"
    (OUT / f"half_spaces{suffix}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"regression_half_spaces{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8",
                                                               newline="\n")
    print("\n".join(lines))
    print(f"rows within h of the lid edges: {summary['rows < h from the lid edges (count)']}")
    return 0


def coverage(arguments) -> int:
    """The general path's near-wall coverage and repeatability on a frozen state: the fused pass alone, A_f^-1 zeroed
    before it. Reference: the one-pipeline build (class 0, every particle), which writes A_f^-1 for every particle with
    a wall pair. Then the split dispatch (the step's: interior + near-wall pipelines, no barrier between them) and the
    near-wall pipeline alone (V7_WALL_CROSSING_SPLIT_TIMING_SKIP=interior), each --repeats times: the rows written must
    be the reference's, and the repeats bit-identical (A_f^-1, A^-1). Then the whole evaluation (fused + force, split)
    twice: bit-identical in every field."""
    out = OUT / "coverage"
    out.mkdir(parents=True, exist_ok=True)
    general_case, state = COVERAGE_STATES[arguments.label]
    state_path = (REPOSITORY_ROOT / state) if state.startswith("logs/") else (STATE_ROOT / state)
    reference_path = out / f"{arguments.label}_reference.npz"
    evaluate(REPOSITORY_ROOT, general_case, state_path, arguments.device, reference_path, fluid_inverse=True,
             split=False, fused_only=True)
    reference = dict(np.load(reference_path))
    reference_rows = (reference["fluid_inverse"] != 0.0).any(axis=1)
    lines = [f"| {arguments.label} | 方式 | 写了 A_f⁻¹ 的行（基准 {int(reference_rows.sum()):,}） | 漏掉的行（整 warp） | "
             "各次之间 A_f⁻¹ / A⁻¹ |", "|---|---|---|---|---|"]
    verdicts = []
    for name, environment_extra in (("split", None), ("near_wall_only", {"V7_WALL_CROSSING_SPLIT_TIMING_SKIP": "interior"})):
        runs = []
        for repeat in range(arguments.repeats):
            path = out / f"{arguments.label}_{name}_{repeat}.npz"
            evaluate(REPOSITORY_ROOT, general_case, state_path, arguments.device, path, fluid_inverse=True,
                     split=True, fused_only=True, environment_extra=environment_extra)
            runs.append(dict(np.load(path)))
        written = [(run["fluid_inverse"] != 0.0).any(axis=1) for run in runs]
        missing = [int((reference_rows & ~rows).sum()) for rows in written]
        extra = [int((rows & ~reference_rows).sum()) for rows in written]
        identical = all(np.array_equal(run["fluid_inverse"].view(np.uint32), runs[0]["fluid_inverse"].view(np.uint32))
                        and np.array_equal(run["correction_inverse"].view(np.uint32),
                                           runs[0]["correction_inverse"].view(np.uint32)) for run in runs[1:])
        verdicts.append(all(value == 0 for value in missing + extra) and identical)
        lines.append(f"| | {name}（{arguments.repeats} 次） | {', '.join(f'{int(rows.sum()):,}' for rows in written)} | "
                     f"{', '.join(str(value) for value in missing)}"
                     + (f"（多出 {', '.join(str(value) for value in extra)}）" if any(extra) else "")
                     + f" | {'逐位相同' if identical else '不同'} |")
    whole = []
    for repeat in range(2):
        path = out / f"{arguments.label}_whole_{repeat}.npz"
        evaluate(REPOSITORY_ROOT, general_case, state_path, arguments.device, path, fluid_inverse=True, split=True)
        whole.append(dict(np.load(path)))
    entry = compare(whole[0], whole[1])
    whole_identical = all(value["rows"] == 0 for value in entry.values())
    verdicts.append(whole_identical)
    lines.append(f"| | 整个冻结评估（融合遍 + 受力，拆分），2 次 | | | "
                 f"{'逐位相同' if whole_identical else '; '.join(f'{k}: {cell(v)}' for k, v in entry.items())} |")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"regression_coverage_{arguments.label}.md").write_text("\n".join(lines) + "\n", encoding="utf-8",
                                                                      newline="\n")
    print("\n".join(lines))
    return 0 if all(verdicts) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    spirv_parser = commands.add_parser("spirv")
    spirv_parser.add_argument("--base", required=True)
    frozen_parser = commands.add_parser("frozen")
    frozen_parser.add_argument("--base", required=True)
    frozen_parser.add_argument("--device", type=int, default=1)
    frozen_parser.add_argument("--labels", default="n250,n50_3d")
    half_parser = commands.add_parser("half-spaces")
    half_parser.add_argument("--device", type=int, default=1)
    half_parser.add_argument("--label", default="n250", choices=sorted(HALF_SPACE_CASES))
    coverage_parser = commands.add_parser("coverage")
    coverage_parser.add_argument("--device", type=int, default=1)
    coverage_parser.add_argument("--label", default="n50_3d", choices=sorted(COVERAGE_STATES))
    coverage_parser.add_argument("--repeats", type=int, default=3)
    general_parser = commands.add_parser("general")
    general_parser.add_argument("--base", required=True)
    general_parser.add_argument("--device", type=int, default=1)
    general_parser.add_argument("--labels", default=",".join(GENERAL_STATES))
    general_parser.add_argument("--tag", default="section6")
    arguments = parser.parse_args()
    return {"spirv": spirv, "frozen": frozen, "half-spaces": half_spaces,
            "coverage": coverage, "general": general}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
