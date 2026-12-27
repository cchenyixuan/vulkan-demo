"""
compile_shaders_v7.py — compile all V5 compute shaders.

Mirrors experiment/v1/compile_shaders_v1.py but operates on
experiment/v7/shaders/*.comp and emits experiment/v7/shaders/spv/.

Same glslc flags as V0 / V1 (`--target-env=vulkan1.2`, `-O`, include path
into the V5 shader dir for `common.glsl` / `helpers.glsl`). Keeping target
env at vulkan1.2 matches VkApplicationInfo.apiVersion and pins SPIR-V at
1.5 — vulkan1.3 trips validation + slows down ~15%.

Usage (run from repo root):
    .venv/Scripts/python.exe experiment/v7/compile_shaders_v7.py
"""

import glob
import os
import subprocess
import sys


def _find_glslc() -> str:
    """Locate glslc cross-platform: $VULKAN_SDK layout first (Windows Bin/
    glslc.exe, Linux bin/glslc or x86_64/bin/glslc), then PATH. On the
    air-gapped server glslc is NOT required at all — the offline kit ships
    precompiled .spv (SPIR-V is platform-independent); this script only
    runs where shaders are (re)compiled."""
    import shutil as _shutil
    sdk = os.environ.get("VULKAN_SDK")
    candidates = []
    if sdk:
        candidates += [sdk + "/Bin/glslc.exe", sdk + "/bin/glslc",
                       sdk + "/x86_64/bin/glslc"]
    else:
        candidates += ["C:/VulkanSDK/1.4.341.1/Bin/glslc.exe",
                       "C:/VulkanSDK/1.4.350.0/Bin/glslc.exe"]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    from_path = _shutil.which("glslc")
    if from_path:
        return from_path
    return candidates[0]   # keep the old error message path


GLSLC = _find_glslc()

V7_SHADER_DIR = os.path.dirname(os.path.abspath(__file__)) + "/shaders"
V7_SPV_DIR = V7_SHADER_DIR + "/spv"


# the wall store's register items with a debug build that takes each back (simulator_v7.WALL_CROSSING_REVERT_SWITCHES)
# (round 2's fourth item, wall_rate_loop, is spec const 142 since wall store round 4, report section 10.5)
WALL_CROSSING_REVERT_ITEMS = ("rule_types", "body_motion", "mirror")

# The copies of the fluid segment, shaders/correction_density_lean.comp and force_lean.comp (claude/wall_store_report.md
# sections 9-10): without a macro they compile to correction_density.comp's / force.comp's SPIR-V byte for byte, for
# simple's build and for crossing's WALL_CROSSING build (check_lean_copies below runs after every compile). Every
# combination of the three items (alone, in pairs, all three), for simple's modules (the fused pass, its
# deep-wall-skip build, force; EXPERIMENTAL, simulator_v7's V7_FLUID_SEGMENT_* switches, off by default) and crossing's.
# Since wall store round 4 (report section 10) two of crossing's builds here are its DEFAULTS (simulator_v7
# _wall_crossing_module_names, by dimension): 2-D correction_density_wall_crossing_lean_zero_z,
# force_wall_crossing_lean_zero_z and, for the near-wall force, force_wall_crossing_lean_zero_z_factored (items (a) and
# (d)); 3-D the plain crossing builds and force_wall_crossing_lean_factored (item (d)).
LEAN_ITEM_MACROS = {"zero_z": "LEAN_ZERO_Z", "distance_squared": "LEAN_DISTANCE_SQUARED",
                    "kernel_range": "LEAN_KERNEL_RANGE"}
LEAN_ITEM_SETS = tuple(tuple(item for index, item in enumerate(LEAN_ITEM_MACROS) if mask >> index & 1)
                       for mask in range(1, 2 ** len(LEAN_ITEM_MACROS)))
# the item sets of the near-wall lanes builds: without items, (a), and with (e) (section 10.7)
LANES_ITEM_SETS = ((), ("zero_z",), ("kernel_range",), ("zero_z", "kernel_range"))


def lean_suffix(items) -> str:
    """The module-name suffix of a set of lean items (simulator_v7 names the same files)."""
    ordered = [item for item in LEAN_ITEM_MACROS if item in items]
    return "_lean_all" if len(ordered) == len(LEAN_ITEM_MACROS) else "_lean_" + "_".join(ordered)


_lean_suffix = lean_suffix


def wall_crossing_module_name(kernel: str, items=(), factored: bool = False, lanes: bool = False) -> str:
    """The name of a crossing build of the copies (simulator_v7 composes the same names): kernel correction_density
    or force, the lean items, item (d) (force only), the near-wall lanes build."""
    name = f"{kernel}_wall_crossing" + (lean_suffix(items) if items else "")
    if factored:
        name += ("" if items else "_lean") + "_factored"
    if lanes:
        name += "_near_wall_lanes"
    return name


LEAN_VARIANTS = (
    *((f"{kernel}{_lean_suffix(items)}", source, (*prefix, *(LEAN_ITEM_MACROS[item] for item in items)))
      for items in LEAN_ITEM_SETS
      for kernel, source, prefix in (("correction_density", "correction_density_lean.comp", ()),
                                     ("correction_density_deep_wall_skip", "correction_density_lean.comp",
                                      ("DEEP_WALL_SKIP",)),
                                     ("force", "force_lean.comp", ()),
                                     ("correction_density_wall_crossing", "correction_density_lean.comp",
                                      ("WALL_CROSSING",)),
                                     ("force_wall_crossing", "force_lean.comp", ("WALL_CROSSING",)))),
    # (d) crossing's near-wall force with M_i out of the pair sums (the default since round 4), without and with every
    # set of items
    *((wall_crossing_module_name("force", items, factored=True), "force_lean.comp",
       ("WALL_CROSSING", "LEAN_FORCE_FACTORED", *(LEAN_ITEM_MACROS[item] for item in items)))
      for items in ((),) + LEAN_ITEM_SETS),
    # section 9.8 / 10: crossing's near-wall pipelines with k invocations per particle (spec const 141 = k), with
    # and without item (a) and (force) item (d), the defaults' combinations; with item (e) as well (section 10.7)
    *((wall_crossing_module_name("correction_density", items, lanes=True), "correction_density_lean.comp",
       ("WALL_CROSSING", "WALL_CROSSING_NEAR_WALL_LANES", *(LEAN_ITEM_MACROS[item] for item in items)))
      for items in LANES_ITEM_SETS),
    *((wall_crossing_module_name("force", items, factored=factored, lanes=True), "force_lean.comp",
       ("WALL_CROSSING", "WALL_CROSSING_NEAR_WALL_LANES", *(LEAN_ITEM_MACROS[item] for item in items),
        *(("LEAN_FORCE_FACTORED",) if factored else ())))
      for items in LANES_ITEM_SETS for factored in (False, True)),
)

# DIAGNOSTIC (report section 10.4, simulator_v7 V7_DISPATCH_TIMELINE=1): 2-D crossing builds with DISPATCH_TIMELINE, the
# per-workgroup SM id and realtime clock of the split passes' dispatches (<build>_timeline): 262156d's default (the
# plain crossing builds), round 4's default ((a), (d)), (a)+(e) with (d), and the lanes builds of the default
TIMELINE_BASES = (
    ("correction_density_wall_crossing", "correction_density_lean.comp", ("WALL_CROSSING",)),
    ("force_wall_crossing", "force_lean.comp", ("WALL_CROSSING",)),
    *((wall_crossing_module_name(kernel, items, factored=factored), source,
       ("WALL_CROSSING", *(LEAN_ITEM_MACROS[item] for item in items), *(("LEAN_FORCE_FACTORED",) if factored else ())))
      for items in (("zero_z",), ("zero_z", "kernel_range"))
      for kernel, source, factored in (("correction_density", "correction_density_lean.comp", False),
                                       ("force", "force_lean.comp", False), ("force", "force_lean.comp", True))),
    (wall_crossing_module_name("correction_density", ("zero_z",), lanes=True), "correction_density_lean.comp",
     ("WALL_CROSSING", "LEAN_ZERO_Z", "WALL_CROSSING_NEAR_WALL_LANES")),
    (wall_crossing_module_name("force", ("zero_z",), factored=True, lanes=True), "force_lean.comp",
     ("WALL_CROSSING", "LEAN_ZERO_Z", "LEAN_FORCE_FACTORED", "WALL_CROSSING_NEAR_WALL_LANES")),
)
TIMELINE_VARIANTS = tuple((f"{name}_timeline", source, (*macros, "DISPATCH_TIMELINE"))
                          for name, source, macros in TIMELINE_BASES)

# General geometry round 3 (numerics.shift_correction directional / gradient; shaders/shift_correction.glsl): the
# SHIFT_CORRECTION builds of crossing's modules (<module>_shift_correction, the copies with the macro; spec const 150
# picks A or B) and of predict.comp (predict_shift_correction). A slab with the correction off runs the modules
# without the macro, which keep their bytes. Item sets: none (3-D) and (a) (2-D), with and without item (d) (force)
# and the near-wall lanes.
SHIFT_CORRECTION_SUFFIX = "_shift_correction"
SHIFT_CORRECTION_VARIANTS = (
    ("predict" + SHIFT_CORRECTION_SUFFIX, "predict.comp", ("SHIFT_CORRECTION",)),
    *((wall_crossing_module_name("correction_density", items, lanes=lanes) + SHIFT_CORRECTION_SUFFIX,
       "correction_density_lean.comp",
       ("WALL_CROSSING", *(LEAN_ITEM_MACROS[item] for item in items),
        *(("WALL_CROSSING_NEAR_WALL_LANES",) if lanes else ()), "SHIFT_CORRECTION"))
      for items in ((), ("zero_z",)) for lanes in (False, True)),
    *((wall_crossing_module_name("force", items, factored=factored, lanes=lanes) + SHIFT_CORRECTION_SUFFIX,
       "force_lean.comp",
       ("WALL_CROSSING", *(LEAN_ITEM_MACROS[item] for item in items), *(("LEAN_FORCE_FACTORED",) if factored else ()),
        *(("WALL_CROSSING_NEAR_WALL_LANES",) if lanes else ()), "SHIFT_CORRECTION"))
      for items in ((), ("zero_z",)) for factored in (False, True) for lanes in (False, True)),
)

# Micropolar terms on wall_boundary crossing (claude/micropolar_crossing_report.md, round 1; shaders/micropolar.glsl):
# the MICROPOLAR builds (<module>_micropolar), loaded instead of the plain modules by a case with
# physics.micropolar.enabled. force: the crossing copy's builds for the default items (none, (a); (d); the lanes), as
# the shift correction's; no build with a mesh, the shift correction or a debug / diagnostic item. The kernels that
# read or write angular_velocity / angular_acceleration besides force: predict, bootstrap_half_kick, defrag, and the
# seam's ghost_send_lanes, expand_ghost_lists, install_migrations. A case without the terms loads none of them.
MICROPOLAR_SUFFIX = "_micropolar"
MICROPOLAR_KERNELS = ("predict", "bootstrap_half_kick", "defrag", "ghost_send_lanes", "expand_ghost_lists",
                      "install_migrations")
MICROPOLAR_VARIANTS = (
    *((kernel + MICROPOLAR_SUFFIX, kernel + ".comp", ("MICROPOLAR",)) for kernel in MICROPOLAR_KERNELS),
    *((wall_crossing_module_name("force", items, factored=factored, lanes=lanes) + MICROPOLAR_SUFFIX,
       "force_lean.comp",
       ("WALL_CROSSING", *(LEAN_ITEM_MACROS[item] for item in items), *(("LEAN_FORCE_FACTORED",) if factored else ()),
        *(("WALL_CROSSING_NEAR_WALL_LANES",) if lanes else ()), "MICROPOLAR"))
      for items in ((), ("zero_z",)) for factored in (False, True) for lanes in (False, True)),
)
# The free wall of the micro-rotation (physics.micropolar.wall_micro_rotation: free; shaders/micropolar.glsl,
# claude/micropolar_mechanism_report.md, the scan of kappa): force's MICROPOLAR builds once more with
# MICROPOLAR_FREE_WALL (<module>_micropolar_free_wall). The other MICROPOLAR kernels do not read a wall.
MICROPOLAR_FREE_WALL_SUFFIX = "_free_wall"
MICROPOLAR_FREE_WALL_VARIANTS = tuple(
    (name + MICROPOLAR_FREE_WALL_SUFFIX, source, (*macros, "MICROPOLAR_FREE_WALL"))
    for name, source, macros in MICROPOLAR_VARIANTS if source == "force_lean.comp")

# DIAGNOSTIC (claude/momentum_balance_report.md, part 2; physics.micropolar.internal_parts): force also writes the fluid
# pairs' sums by term (shaders/micropolar_internal_parts.glsl). The two builds of a 2-D run: interior and near-wall (d).
MICROPOLAR_INTERNAL_PARTS_SUFFIX = "_internal_parts"
MICROPOLAR_INTERNAL_PARTS_VARIANTS = tuple(
    (wall_crossing_module_name("force", ("zero_z",), factored=factored, lanes=False) + MICROPOLAR_SUFFIX
     + MICROPOLAR_INTERNAL_PARTS_SUFFIX, "force_lean.comp",
     ("WALL_CROSSING", LEAN_ITEM_MACROS["zero_z"], *(("LEAN_FORCE_FACTORED",) if factored else ()), "MICROPOLAR",
      "MICROPOLAR_INTERNAL_PARTS"))
    for factored in (False, True))

# General geometry phase 2, round 6 (triangle meshes; shaders/wall_boundary.glsl, the WALL_CROSSING_MESH section): the
# WALL_CROSSING_MESH builds of crossing's modules (<module>_mesh, the copies with the macro: the signed-distance
# texture at set 1 binding 15 and the pair geometry read from it, spec const 143 = 2). A slab without a mesh runs the
# modules without the macro, which keep their bytes. Item sets as the shift correction's: none (3-D) and (a) (2-D),
# with and without item (d) (force) and the near-wall lanes. No SHIFT_CORRECTION build with a mesh.
MESH_SUFFIX = "_mesh"
MESH_VARIANTS = (
    *((wall_crossing_module_name("correction_density", items, lanes=lanes) + MESH_SUFFIX,
       "correction_density_lean.comp",
       ("WALL_CROSSING", *(LEAN_ITEM_MACROS[item] for item in items),
        *(("WALL_CROSSING_NEAR_WALL_LANES",) if lanes else ()), "WALL_CROSSING_MESH"))
      for items in ((), ("zero_z",)) for lanes in (False, True)),
    *((wall_crossing_module_name("force", items, factored=factored, lanes=lanes) + MESH_SUFFIX,
       "force_lean.comp",
       ("WALL_CROSSING", *(LEAN_ITEM_MACROS[item] for item in items), *(("LEAN_FORCE_FACTORED",) if factored else ()),
        *(("WALL_CROSSING_NEAR_WALL_LANES",) if lanes else ()), "WALL_CROSSING_MESH"))
      for items in ((), ("zero_z",)) for factored in (False, True) for lanes in (False, True)),
)

# General geometry phase 2, round 7 (shaders/wall_boundary.glsl, the WALL_CROSSING_MESH_NORMAL section): the builds
# whose pair geometry takes the crossing from the two ends' distances and normals (<module>_mesh_normal: the mesh
# builds' macro and WALL_CROSSING_MESH_NORMAL; spec const 162 the formula, 163 the texel, 164 the shift's volume). The
# <module>_mesh builds keep their bytes.
MESH_NORMAL_SUFFIX = "_mesh_normal"
MESH_NORMAL_VARIANTS = tuple((name[:-len(MESH_SUFFIX)] + MESH_NORMAL_SUFFIX, source, (*macros, "WALL_CROSSING_MESH_NORMAL"))
                             for name, source, macros in MESH_VARIANTS)

# General geometry phase 2, round 8 (shaders/wall_boundary.glsl, the WALL_CROSSING_MESH_PLANES section): the builds of
# the unified crossing (<module>_mesh_planes: the mesh builds' macro and WALL_CROSSING_MESH_PLANES; every wall record
# carries its planes, one path for every pair; spec const 163 the texel, 164 the shift's volume). The <module>_mesh and
# <module>_mesh_normal builds keep their bytes.
MESH_PLANES_SUFFIX = "_mesh_planes"
MESH_PLANES_VARIANTS = tuple((name[:-len(MESH_SUFFIX)] + MESH_PLANES_SUFFIX, source, (*macros, "WALL_CROSSING_MESH_PLANES"))
                             for name, source, macros in MESH_VARIANTS)

# General geometry phase 2 round 6, the wall-volume experiment (numerics.wall_crossing.wall_shift_volume wall): force's
# builds whose wall segment takes the wall record's volume in the particle shifting (macro
# WALL_CROSSING_WALL_VOLUME_SHIFT; without it the source compiles to the same bytes as before)
WALL_VOLUME_SUFFIX = "_wall_volume"
WALL_VOLUME_VARIANTS = tuple(
    (wall_crossing_module_name("force", items, factored=factored, lanes=lanes) + WALL_VOLUME_SUFFIX, "force_lean.comp",
     ("WALL_CROSSING", *(LEAN_ITEM_MACROS[item] for item in items), *(("LEAN_FORCE_FACTORED",) if factored else ()),
      *(("WALL_CROSSING_NEAR_WALL_LANES",) if lanes else ()), "WALL_CROSSING_WALL_VOLUME_SHIFT"))
    for items in ((), ("zero_z",)) for factored in (False, True) for lanes in (False, True))

# E39 B4: (output name, source, preprocessor macros): a source compiled a
# second time with -D<macro> into spv/<output name>.comp.spv. The variant's code
# sits in the source behind #ifdef, so the plain build of the source (no macro)
# is the same SPIR-V as before.
SHADER_VARIANTS = (
    ("correction_deep_wall_skip", "correction.comp", ("DEEP_WALL_SKIP",)),
    # dynamic load balancing (utils/balance_v7.py): the grid origin in x read from DynamicOriginBuffer (set 3
    # binding 14) instead of specialization constant 7
    ("predict_dynamic_origin", "predict.comp", ("DYNAMIC_ORIGIN",)),
    ("initialize_voxelization_dynamic_origin", "initialize_voxelization.comp", ("DYNAMIC_ORIGIN",)),
    ("density_deep_wall_skip", "density.comp", ("DEEP_WALL_SKIP",)),
    # E39 B1: the fused correction + density kernel with B4's deep-wall skip
    ("correction_density_deep_wall_skip", "correction_density.comp", ("DEEP_WALL_SKIP",)),
    # E39 B3: a workgroup segment of force_deep_interior_scratch (spec constant 115 = its first thread)
    ("force_segment", "force.comp", ("FORCE_SEGMENT",)),
    # wall_boundary crossing (case.yaml numerics.wall_boundary: crossing; plan C, the static wall store): the fused
    # correction + density pass and force with a fluid segment (the pool's neighbours) and a wall segment (the wall
    # store's), shaders/wall_boundary.glsl. A crossing slab builds every correction_density_* and force_* pipeline
    # from these two modules; spec const 131 (the dispatch class) gives organisation (A) one pipeline or (B) the
    # interior and near-wall pipelines. simple / adami keep the plain modules.
    ("correction_density_wall_crossing", "correction_density.comp", ("WALL_CROSSING",)),
    ("force_wall_crossing", "force.comp", ("WALL_CROSSING",)),
    # DIAGNOSTIC (V7_WALL_CROSSING_DIFFUSION_SUMMED=1): the density diffusion of the wall neighbours applied after the
    # loop as the particle-pool version did, to measure the pair-by-pair form against it (claude/wall_store_report.md)
    ("correction_density_wall_crossing_diffusion_summed", "correction_density.comp",
     ("WALL_CROSSING", "WALL_CROSSING_DIFFUSION_SUMMED")),
    # DEBUG: each register item of the wall store's near-wall pipelines taken back on its own (V7_WALL_CROSSING_*),
    # to time it alone (claude/wall_store_report.md)
    *((f"{kernel}_wall_crossing_revert_{item}", source, ("WALL_CROSSING", f"WALL_CROSSING_REVERT_{item.upper()}"))
      for kernel, source in (("correction_density", "correction_density.comp"), ("force", "force.comp"))
      for item in WALL_CROSSING_REVERT_ITEMS),
    # EXPERIMENTAL (section 9): the lean copies' builds (LEAN_VARIANTS above)
    *LEAN_VARIANTS,
    # DIAGNOSTIC (section 10.4): the dispatch timeline builds (TIMELINE_VARIANTS above)
    *TIMELINE_VARIANTS,
    # general geometry round 3: numerics.shift_correction (SHIFT_CORRECTION_VARIANTS above)
    *SHIFT_CORRECTION_VARIANTS,
    # EXPERIMENT (claude/spherical_couette_strain_report.md; off by default, loaded only by V7_POSITION_COMPENSATION=1):
    # predict with the displacement the float32 position cannot hold carried in extension_fields.xyz
    ("predict_position_compensation", "predict.comp", ("POSITION_COMPENSATION",)),
    # the micropolar terms on wall_boundary crossing (MICROPOLAR_VARIANTS above)
    *MICROPOLAR_VARIANTS,
    # the free wall of the micro-rotation (MICROPOLAR_FREE_WALL_VARIANTS above)
    *MICROPOLAR_FREE_WALL_VARIANTS,
    # the fluid pairs' sums by term (MICROPOLAR_INTERNAL_PARTS_VARIANTS above)
    *MICROPOLAR_INTERNAL_PARTS_VARIANTS,
    # general geometry phase 2 round 6: triangle meshes (MESH_VARIANTS above)
    *MESH_VARIANTS,
    # general geometry phase 2 round 6: the wall-volume experiment (WALL_VOLUME_VARIANTS above), and the fluid
    # relaxation's shift with every neighbour's own volume (fluid_relax_v7.WALL_VOLUME_SHADER)
    *WALL_VOLUME_VARIANTS,
    ("fluid_relax_wall_volume", "fluid_relax.comp", ("FLUID_RELAX_WALL_VOLUME_SHIFT",)),
    # phase 2 round 9: wall_shift_volume relative in the fluid relaxation (walls packed with -V_j)
    ("fluid_relax_wall_volume_relative", "fluid_relax.comp", ("FLUID_RELAX_WALL_VOLUME_RELATIVE",)),
    # general geometry phase 2 round 7: the crossing from distances and normals (MESH_NORMAL_VARIANTS above)
    *MESH_NORMAL_VARIANTS,
    # general geometry phase 2 round 8: the unified crossing (MESH_PLANES_VARIANTS above)
    *MESH_PLANES_VARIANTS,
    # DIAGNOSTIC (th552, claude/hydrostatic_th552_report_20261205.md; off by default, loaded only by their switch on
    # an adami slab): D1 V7_ADAMI_WALL_DENSITY=eos - the wall pass stores rho_w = rho0 (1 + p_w / B)^(1 / gamma);
    # D2 V7_ADAMI_WALL_DIFFUSION=0 - the fused pass without fluid-wall pairs in the density diffusion
    ("wall_extrapolate_adami_eos", "wall_extrapolate.comp", ("ADAMI_WALL_DENSITY_EOS",)),
    ("correction_density_adami_no_wall_diffusion", "correction_density.comp", ("ADAMI_NO_WALL_DIFFUSION",)),
    # DIAGNOSTIC (th553 (b), claude/hydrostatic_th553_report_20261206.md; off by default, loaded only by
    # V7_ADAMI_VOLUME_CONSTRAINT=1 on an adami slab with numerics.volume_constraint): crossing's constraint term in
    # the adami fused pass
    ("correction_density_adami_volume_constraint", "correction_density.comp", ("ADAMI_VOLUME_CONSTRAINT",)),
)


def glslc_command(source: str, output: str, macros=()) -> list:
    """The glslc invocation of every build (this script and the SPIR-V
    freshness check of _test_seam_layout.py)."""
    return [GLSLC, "--target-env=vulkan1.2", "-O", *(f"-D{macro}" for macro in macros),
            "-I", V7_SHADER_DIR, source, "-o", output]


def _run_glslc(source: str, output: str, macros=()) -> None:
    command = glslc_command(source, output, macros)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ERROR compiling {os.path.basename(source)}:\n{result.stderr}",
              file=sys.stderr)
        sys.exit(1)


def compile_v7_shaders() -> None:
    if not os.path.isfile(GLSLC):
        sys.exit(f"glslc not found at {GLSLC}. Set VULKAN_SDK env var "
                 f"to your install root.")
    if not os.path.isdir(V7_SHADER_DIR):
        sys.exit(f"V5 shader dir not found: {V7_SHADER_DIR}")
    os.makedirs(V7_SPV_DIR, exist_ok=True)
    render_spv_dir = os.path.join(V7_SPV_DIR, "render")
    os.makedirs(render_spv_dir, exist_ok=True)

    sources = sorted(glob.glob(os.path.join(V7_SHADER_DIR, "*.comp")))
    n_compiled = 0
    n_skipped = 0
    for source in sources:
        name = os.path.basename(source)
        if name.startswith("_"):
            print(f"[v4] skip {name} (underscore-prefixed)")
            n_skipped += 1
            continue
        output = os.path.join(V7_SPV_DIR, f"{name}.spv")
        print(f"[v4] {name}")
        _run_glslc(source, output)
        n_compiled += 1
    for variant_name, source_name, macros in SHADER_VARIANTS:
        output = os.path.join(V7_SPV_DIR, f"{variant_name}.comp.spv")
        print(f"[v4] {variant_name} ({source_name} -D{' -D'.join(macros)})")
        _run_glslc(os.path.join(V7_SHADER_DIR, source_name), output, macros)
        n_compiled += 1

    # Render shaders (.vert / .frag) live in shaders/render/
    render_sources = sorted(
        glob.glob(os.path.join(V7_SHADER_DIR, "render", "*.vert"))
        + glob.glob(os.path.join(V7_SHADER_DIR, "render", "*.frag")))
    for source in render_sources:
        name = os.path.basename(source)
        output = os.path.join(render_spv_dir, f"{name}.spv")
        print(f"[v4/render] {name}")
        _run_glslc(source, output)
        n_compiled += 1

    print(f"[v4] compiled {n_compiled} shaders, skipped {n_skipped}")
    check_lean_copies()


def check_lean_copies() -> None:
    """The copies correction_density_lean.comp / force_lean.comp must stay the originals without a macro: their plain
    builds equal correction_density.comp.spv / force.comp.spv, and their WALL_CROSSING builds equal
    correction_density_wall_crossing.comp.spv / force_wall_crossing.comp.spv, byte for byte (crossing's defaults are
    built from the copies since wall store round 4; an edit to one file and not the other fails here)."""
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        for kernel in ("correction_density", "force"):
            for macros, original in (((), f"{kernel}.comp.spv"),
                                     (("WALL_CROSSING",), f"{kernel}_wall_crossing.comp.spv")):
                output = os.path.join(directory, f"{kernel}_{len(macros)}.spv")
                _run_glslc(os.path.join(V7_SHADER_DIR, f"{kernel}_lean.comp"), output, macros)
                with open(output, "rb") as copy, open(os.path.join(V7_SPV_DIR, original), "rb") as reference:
                    if copy.read() != reference.read():
                        sys.exit(f"ERROR: {kernel}_lean.comp {' '.join(macros) or '(no macro)'} differs from "
                                 f"{original}: keep the copy and the original in step")
    print("[v4] lean copies: byte-identical to the originals (plain and WALL_CROSSING builds)")


if __name__ == "__main__":
    compile_v7_shaders()
