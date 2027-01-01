"""
compile_shaders_v13.py — compile all V5 compute shaders.

Mirrors experiment/v1/compile_shaders_v1.py but operates on
experiment/v13/shaders/*.comp and emits experiment/v13/shaders/spv/.

Same glslc flags as V0 / V1 (`--target-env=vulkan1.2`, `-O`, include path
into the V5 shader dir for `common.glsl` / `helpers.glsl`). Keeping target
env at vulkan1.2 matches VkApplicationInfo.apiVersion and pins SPIR-V at
1.5 — vulkan1.3 trips validation + slows down ~15%.

Usage (run from repo root):
    .venv/Scripts/python.exe experiment/v13/compile_shaders_v13.py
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

V13_SHADER_DIR = os.path.dirname(os.path.abspath(__file__)) + "/shaders"
V13_SPV_DIR = V13_SHADER_DIR + "/spv"


# E39 B4: (output name, source, preprocessor macros): a source compiled a
# second time with -D<macro> into spv/<output name>.comp.spv. The variant's code
# sits in the source behind #ifdef, so the plain build of the source (no macro)
# is the same SPIR-V as before.
SHADER_VARIANTS = (
    ("correction_deep_wall_skip", "correction.comp", ("DEEP_WALL_SKIP",)),
    # V13 dynamic load balancing: the grid origin in x read from the status buffer instead of spec constant 7
    ("predict_dynamic_origin", "predict.comp", ("DYNAMIC_ORIGIN",)),
    ("initialize_voxelization_dynamic_origin", "initialize_voxelization.comp", ("DYNAMIC_ORIGIN",)),
    ("density_deep_wall_skip", "density.comp", ("DEEP_WALL_SKIP",)),
    # E39 B1: the fused correction + density kernel with B4's deep-wall skip
    ("correction_density_deep_wall_skip", "correction_density.comp", ("DEEP_WALL_SKIP",)),
    # numerics.wall_density_diffusion: pressure (adami walls): a wall enters the diffusion at rho0 + p_w / c0^2
    # (both options' builds also carry ADAMI_WALL_SELF_SKIP: a wall particle as self is not traversed)
    ("correction_density_wall_diffusion_pressure", "correction_density.comp",
     ("ADAMI_WALL_DIFFUSION_PRESSURE", "ADAMI_WALL_SELF_SKIP")),
    ("correction_density_deep_wall_skip_wall_diffusion_pressure", "correction_density.comp",
     ("DEEP_WALL_SKIP", "ADAMI_WALL_DIFFUSION_PRESSURE", "ADAMI_WALL_SELF_SKIP")),
    # numerics.wall_density_diffusion: none (adami walls): no fluid-wall pair in the density diffusion
    ("correction_density_no_wall_diffusion", "correction_density.comp",
     ("ADAMI_NO_WALL_DIFFUSION", "ADAMI_WALL_SELF_SKIP")),
    ("correction_density_deep_wall_skip_no_wall_diffusion", "correction_density.comp",
     ("DEEP_WALL_SKIP", "ADAMI_NO_WALL_DIFFUSION", "ADAMI_WALL_SELF_SKIP")),
    # E39 B3: a workgroup segment of force_deep_interior_scratch (spec constant 115 = its first thread)
    ("force_segment", "force.comp", ("FORCE_SEGMENT",)),
    # numerics.free_surface: true (shaders/free_surface.glsl) - both sweeps: force and its segment build, and the
    # fused first sweep without a fluid-wall pair in the density diffusion (plain / deep-wall skip): the
    # configuration is adami walls with wall_density_diffusion none, the loader refuses the other two options
    ("force_free_surface", "force.comp", ("FREE_SURFACE",)),
    ("force_segment_free_surface", "force.comp", ("FORCE_SEGMENT", "FREE_SURFACE")),
    # numerics.wall_slip: free - no viscous pair between a fluid and a wall particle (force.comp WALL_FREE_SLIP),
    # alone and with the free-surface build
    ("force_free_slip", "force.comp", ("WALL_FREE_SLIP",)),
    ("force_segment_free_slip", "force.comp", ("FORCE_SEGMENT", "WALL_FREE_SLIP")),
    # numerics.wall_slip: wall_function (branch v13-wall-law) - the no-slip pair with Werner and Wengle's wall
    # shear, alone and with the free-surface build
    ("force_wall_function", "force.comp", ("WALL_FUNCTION",)),
    ("force_segment_wall_function", "force.comp", ("FORCE_SEGMENT", "WALL_FUNCTION")),
    ("force_free_surface_wall_function", "force.comp", ("FREE_SURFACE", "WALL_FUNCTION")),
    ("force_segment_free_surface_wall_function", "force.comp", ("FORCE_SEGMENT", "FREE_SURFACE", "WALL_FUNCTION")),
    ("force_free_surface_free_slip", "force.comp", ("FREE_SURFACE", "WALL_FREE_SLIP")),
    ("force_segment_free_surface_free_slip", "force.comp", ("FORCE_SEGMENT", "FREE_SURFACE", "WALL_FREE_SLIP")),
    ("correction_density_no_wall_diffusion_free_surface", "correction_density.comp",
     ("ADAMI_NO_WALL_DIFFUSION", "ADAMI_WALL_SELF_SKIP", "FREE_SURFACE")),
    ("correction_density_deep_wall_skip_no_wall_diffusion_free_surface", "correction_density.comp",
     ("DEEP_WALL_SKIP", "ADAMI_NO_WALL_DIFFUSION", "ADAMI_WALL_SELF_SKIP", "FREE_SURFACE")),
    # v17: the sorted-copy build of the fused kernel with the deep-wall skip
    ("correction_density_shadow_deep_wall_skip", "correction_density_shadow.comp", ("DEEP_WALL_SKIP",)),
)


DYNAMIC_GRID_SUFFIX = "_dynamic_grid"


def dynamic_grid_builds() -> list:
    """(output name, source, macros) of the -DDYNAMIC_GRID build of every compute module: each *.comp and each
    entry of SHADER_VARIANTS except the two DYNAMIC_ORIGIN ones (the two-slab anchored scheme's; the dynamic
    grid buffer carries the origin itself)."""
    builds = []
    for source in sorted(glob.glob(os.path.join(V13_SHADER_DIR, "*.comp"))):
        name = os.path.basename(source)
        if not name.startswith("_"):
            builds.append((name[:-len(".comp")] + DYNAMIC_GRID_SUFFIX, name, ("DYNAMIC_GRID",)))
    for variant_name, source_name, macros in SHADER_VARIANTS:
        if "DYNAMIC_ORIGIN" not in macros:
            builds.append((variant_name + DYNAMIC_GRID_SUFFIX, source_name, tuple(macros) + ("DYNAMIC_GRID",)))
    return builds


def glslc_command(source: str, output: str, macros=()) -> list:
    """The glslc invocation of every build (this script and the SPIR-V
    freshness check of _test_seam_layout.py)."""
    return [GLSLC, "--target-env=vulkan1.2", "-O", *(f"-D{macro}" for macro in macros),
            "-I", V13_SHADER_DIR, source, "-o", output]


def _run_glslc(source: str, output: str, macros=()) -> None:
    command = glslc_command(source, output, macros)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ERROR compiling {os.path.basename(source)}:\n{result.stderr}",
              file=sys.stderr)
        sys.exit(1)


def compile_v13_shaders() -> None:
    if not os.path.isfile(GLSLC):
        sys.exit(f"glslc not found at {GLSLC}. Set VULKAN_SDK env var "
                 f"to your install root.")
    if not os.path.isdir(V13_SHADER_DIR):
        sys.exit(f"V5 shader dir not found: {V13_SHADER_DIR}")
    os.makedirs(V13_SPV_DIR, exist_ok=True)
    render_spv_dir = os.path.join(V13_SPV_DIR, "render")
    os.makedirs(render_spv_dir, exist_ok=True)

    sources = sorted(glob.glob(os.path.join(V13_SHADER_DIR, "*.comp")))
    n_compiled = 0
    n_skipped = 0
    for source in sources:
        name = os.path.basename(source)
        if name.startswith("_"):
            print(f"[v4] skip {name} (underscore-prefixed)")
            n_skipped += 1
            continue
        output = os.path.join(V13_SPV_DIR, f"{name}.spv")
        print(f"[v4] {name}")
        _run_glslc(source, output)
        n_compiled += 1
    for variant_name, source_name, macros in SHADER_VARIANTS:
        output = os.path.join(V13_SPV_DIR, f"{variant_name}.comp.spv")
        print(f"[v4] {variant_name} ({source_name} -D{' -D'.join(macros)})")
        _run_glslc(os.path.join(V13_SHADER_DIR, source_name), output, macros)
        n_compiled += 1
    # V13 N-slab dynamic load balancing: every compute module once more with -DDYNAMIC_GRID
    for variant_name, source_name, macros in dynamic_grid_builds():
        output = os.path.join(V13_SPV_DIR, f"{variant_name}.comp.spv")
        _run_glslc(os.path.join(V13_SHADER_DIR, source_name), output, macros)
        n_compiled += 1
    print(f"[v4] {len(dynamic_grid_builds())} *_dynamic_grid builds")

    # Render shaders (.vert / .frag) live in shaders/render/
    render_sources = sorted(
        glob.glob(os.path.join(V13_SHADER_DIR, "render", "*.vert"))
        + glob.glob(os.path.join(V13_SHADER_DIR, "render", "*.frag")))
    for source in render_sources:
        name = os.path.basename(source)
        output = os.path.join(render_spv_dir, f"{name}.spv")
        print(f"[v4/render] {name}")
        _run_glslc(source, output)
        n_compiled += 1

    print(f"[v4] compiled {n_compiled} shaders, skipped {n_skipped}")


if __name__ == "__main__":
    compile_v13_shaders()
