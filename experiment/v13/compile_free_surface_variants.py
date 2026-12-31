"""compile_free_surface_variants.py VARIANT [VARIANT ...] [--out-root DIR] [--list] [--compare-tracked]

Compiles the whole set of compute modules (every *.comp, every entry of compile_shaders_v13.SHADER_VARIANTS and the
*_dynamic_grid builds, the glslc flags of compile_shaders_v13) once more with the macros of a free-surface scheme
variant and of the rules taken away (shaders/free_surface.glsl, "Scheme variants and one-rule switches"), into
OUT_ROOT/VARIANT/ (default logs/v13/ablation/spv/VARIANT). A run takes the folder through V13_SPV_DIR. The tracked
SPIR-V in shaders/spv is never written.

VARIANT = SCHEME or SCHEME-RULE[+RULE...], e.g. A, D2, E1-R4, A-R9+R10:

    A    the tracked build (no macro: the folder holds the tracked SPIR-V byte for byte, --compare-tracked checks it)
    D    plain sums below lambda = 0.88 (3-D), shift and reinitialisation at 0.75
    D2   0.88 (3-D) for all three
    E1   blended correction, pressure pair P_i L~_i + P_j L~_j
    E2   blended correction, pressure pair P_i L~_j + P_j L~_i
    B    no kernel gradient correction (run with numerics.use_kcg_correction: false)
    R1 ... R12, R11b, P   one rule taken away (section 8.8 of claude/free_surface_dam_break.md)
"""
import argparse
import concurrent.futures
import os
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from experiment.v13 import compile_shaders_v13  # noqa: E402

SCHEMES = {
    "A": (),
    "D": ("FREE_SURFACE_CORRECTION_THRESHOLD_BETWEEN_LAYERS",),
    "D2": ("FREE_SURFACE_THRESHOLD_BETWEEN_LAYERS",),
    "E1": ("FREE_SURFACE_BLENDED_PAIR_OWN",),
    "E2": ("FREE_SURFACE_BLENDED_PAIR_CROSSED",),
    "B": ("FREE_SURFACE_PLAIN_SUMS_REPAIR",),
}
RULES = {
    "R1": "FREE_SURFACE_ABLATION_CORRECTED_SUMS",
    "R2": "FREE_SURFACE_ABLATION_SINGULAR_AS_INTERIOR",
    "R3": "FREE_SURFACE_ABLATION_TENSION_SWITCH",
    "R4": "FREE_SURFACE_ABLATION_SHIFT_SPRAY",
    "R5": "FREE_SURFACE_ABLATION_NO_SURFACE_SHIFT",
    "R6": "FREE_SURFACE_ABLATION_SHIFT_THINNED_INTERIOR",
    "R7": "FREE_SURFACE_ABLATION_WALL_SHIFT_THRESHOLD",
    "R8": "FREE_SURFACE_ABLATION_NO_REINITIALISATION",
    "R9": "FREE_SURFACE_ABLATION_WALL_SURFACE_DEFICIT",
    "R10": "FREE_SURFACE_ABLATION_WALL_INTERIOR_DEFICIT",
    "R11": "FREE_SURFACE_ABLATION_WALL_PAIR_PULLS",
    "R11b": "FREE_SURFACE_ABLATION_WALL_PRESSURE_CLAMP",
    "R12": "FREE_SURFACE_ABLATION_WALL_ENTERED",
    "P": "FREE_SURFACE_ABLATION_REDUCED_SHIFT_LAW",
}
DEFAULT_OUT_ROOT = pathlib.Path(__file__).resolve().parents[2] / "logs" / "v13" / "ablation" / "spv"


def variant_macros(variant: str) -> tuple:
    scheme, _, rules = variant.partition("-")
    if scheme not in SCHEMES:
        raise SystemExit(f"{variant}: scheme {scheme!r} is not one of {', '.join(SCHEMES)}")
    macros = list(SCHEMES[scheme])
    for rule in filter(None, rules.split("+")):
        if rule not in RULES:
            raise SystemExit(f"{variant}: rule {rule!r} is not one of {', '.join(RULES)}")
        macros.append(RULES[rule])
    return tuple(macros)


def module_builds() -> list:
    """(output file name, source path, macros) of every tracked compute module."""
    shader_directory = pathlib.Path(compile_shaders_v13.V13_SHADER_DIR)
    builds = [(f"{source.name}.spv", source, ()) for source in sorted(shader_directory.glob("*.comp"))
              if not source.name.startswith("_")]
    builds += [(f"{name}.comp.spv", shader_directory / source_name, tuple(macros))
               for name, source_name, macros in compile_shaders_v13.SHADER_VARIANTS]
    builds += [(f"{name}.comp.spv", shader_directory / source_name, tuple(macros))
               for name, source_name, macros in compile_shaders_v13.dynamic_grid_builds()]
    return builds


def compile_variant(variant: str, out_root: pathlib.Path, compare_tracked: bool) -> int:
    extra = variant_macros(variant)
    folder = out_root / variant
    folder.mkdir(parents=True, exist_ok=True)
    builds = module_builds()

    def run(build):
        name, source, macros = build
        command = compile_shaders_v13.glslc_command(str(source), str(folder / name), macros + extra)
        result = subprocess.run(command, capture_output=True, text=True)
        return name, result.returncode, result.stderr.strip()

    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as pool:
        for name, code, message in pool.map(run, builds):
            if code != 0:
                failures += 1
                print(f"  {variant}: {name} FAILED\n{message[:1500]}")
    tracked = pathlib.Path(compile_shaders_v13.V13_SPV_DIR)
    differing = sorted(name for name, _, _ in builds
                       if (folder / name).is_file() and (folder / name).read_bytes() != (tracked / name).read_bytes())
    (folder / "MACROS.txt").write_text(" ".join(extra) + "\n", encoding="utf-8")
    print(f"{variant}: {len(builds) - failures} of {len(builds)} modules in {folder}; macros "
          f"{' '.join(extra) or '(none)'}; {len(differing)} differ from the tracked SPIR-V"
          + (f": {', '.join(name[:-len('.comp.spv')] for name in differing[:4])}"
             + (" ..." if len(differing) > 4 else "") if differing else ""))
    if compare_tracked and (differing or failures):
        print(f"{variant}: NOT the tracked SPIR-V")
        return 1
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("variants", nargs="*")
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--compare-tracked", action="store_true",
                        help="fail unless every module equals the tracked SPIR-V (for the variant A)")
    arguments = parser.parse_args()
    if arguments.list:
        for name, macros in SCHEMES.items():
            print(f"{name:5s} {' '.join(macros) or '(the tracked build)'}")
        for name, macro in RULES.items():
            print(f"{name:5s} {macro}")
        return 0
    status = 0
    for variant in arguments.variants:
        status |= compile_variant(variant, pathlib.Path(arguments.out_root), arguments.compare_tracked)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
