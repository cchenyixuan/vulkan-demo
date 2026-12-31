"""compile_shader_variant.py NAME [--define MACRO ...] [--shader-dir DIR] [--out-root DIR] [--compare-tracked]

Compiles the whole set of compute modules (every *.comp, every entry of compile_shaders_v13.SHADER_VARIANTS and the
*_dynamic_grid builds, the glslc flags of compile_shaders_v13) once more into OUT_ROOT/NAME/ (default
logs/v13/ablation/spv/NAME): with extra preprocessor macros (--define), and / or from another source folder
(--shader-dir, e.g. a patched copy of shaders/ that tries one change). A run takes the folder through V13_SPV_DIR
(analysis/free_surface_ablation_runs.py does). The tracked SPIR-V in shaders/spv is never written.

Without --define and --shader-dir the folder holds the tracked SPIR-V byte for byte; --compare-tracked checks it and
fails otherwise (the freshness check of _test_seam_layout.check_spirv_current, as a command).

History: until 2027-01-01 this was compile_free_surface_variants.py with a table of free-surface scheme variants and
one-rule switches (macros in shaders/free_surface.glsl). The comparison is done (claude/free_surface_dam_break.md,
section 8.8), the rule set is fixed, the macros are gone; commit eb52b122 holds the sources that rebuild those
variants.
"""
import argparse
import concurrent.futures
import os
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from experiment.v13 import compile_shaders_v13  # noqa: E402

DEFAULT_OUT_ROOT = pathlib.Path(__file__).resolve().parents[2] / "logs" / "v13" / "ablation" / "spv"


def module_builds(shader_directory: pathlib.Path) -> list:
    """(output file name, source path, macros) of every compute module of the tracked build, sources taken from
    shader_directory."""
    builds = [(f"{source.name}.spv", source, ()) for source in sorted(shader_directory.glob("*.comp"))
              if not source.name.startswith("_")]
    builds += [(f"{name}.comp.spv", shader_directory / source_name, tuple(macros))
               for name, source_name, macros in compile_shaders_v13.SHADER_VARIANTS]
    builds += [(f"{name}.comp.spv", shader_directory / source_name, tuple(macros))
               for name, source_name, macros in compile_shaders_v13.dynamic_grid_builds()]
    return builds


def glslc_command(source: pathlib.Path, output: pathlib.Path, macros: tuple, include: pathlib.Path) -> list:
    """compile_shaders_v13.glslc_command with the include path of the source folder in use."""
    command = compile_shaders_v13.glslc_command(str(source), str(output), macros)
    command[command.index("-I") + 1] = str(include)
    return command


def compile_variant(name: str, extra: tuple, shader_directory: pathlib.Path, out_root: pathlib.Path,
                    compare_tracked: bool) -> int:
    folder = out_root / name
    folder.mkdir(parents=True, exist_ok=True)
    builds = module_builds(shader_directory)

    def run(build):
        output_name, source, macros = build
        result = subprocess.run(glslc_command(source, folder / output_name, macros + extra, shader_directory),
                                capture_output=True, text=True)
        return output_name, result.returncode, result.stderr.strip()

    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as pool:
        for output_name, code, message in pool.map(run, builds):
            if code != 0:
                failures += 1
                print(f"  {name}: {output_name} FAILED\n{message[:1500]}")
    tracked = pathlib.Path(compile_shaders_v13.V13_SPV_DIR)
    differing = sorted(output_name for output_name, _, _ in builds
                       if (folder / output_name).is_file()
                       and (folder / output_name).read_bytes() != (tracked / output_name).read_bytes())
    (folder / "MACROS.txt").write_text(f"macros: {' '.join(extra) or '(none)'}\nsources: {shader_directory}\n",
                                       encoding="utf-8")
    print(f"{name}: {len(builds) - failures} of {len(builds)} modules in {folder}; macros "
          f"{' '.join(extra) or '(none)'}; {len(differing)} differ from the tracked SPIR-V"
          + (f": {', '.join(item[:-len('.comp.spv')] for item in differing[:4])}"
             + (" ..." if len(differing) > 4 else "") if differing else ""))
    if compare_tracked and (differing or failures):
        print(f"{name}: NOT the tracked SPIR-V")
        return 1
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("name")
    parser.add_argument("--define", action="append", default=[], metavar="MACRO")
    parser.add_argument("--shader-dir", default=compile_shaders_v13.V13_SHADER_DIR)
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--compare-tracked", action="store_true",
                        help="fail unless every module equals the tracked SPIR-V")
    arguments = parser.parse_args()
    return compile_variant(arguments.name, tuple(arguments.define), pathlib.Path(arguments.shader_dir),
                           pathlib.Path(arguments.out_root), arguments.compare_tracked)


if __name__ == "__main__":
    raise SystemExit(main())
