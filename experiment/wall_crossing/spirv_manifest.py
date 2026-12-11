"""
spirv_manifest.py - experiment/v7/shaders/spv/MANIFEST.txt: the sha256 and size of every tracked compute SPIR-V file and
(since the general geometry, claude/general_geometry_report.md) of every shader source, and its checks.

    .venv/Scripts/python.exe -m experiment.wall_crossing.spirv_manifest write --note-file NOTE.txt [--base CHECKOUT]
    .venv/Scripts/python.exe -m experiment.wall_crossing.spirv_manifest check

write: every module (the plain *.comp builds and compile_shaders_v7.SHADER_VARIANTS) is compiled fresh into a temporary
directory with the build's own glslc command; every tracked file must equal its fresh build. The manifest keeps its
header up to the "check:" line, gets the note (what changed, in the header's style) and the results (fresh build;
against --base's spv directory: identical / changed / new / gone, and whether every simple / adami module - every
non-crossing build - is identical), then the SPIR-V table and the source table.
check: the tracked SPIR-V and the sources against the manifest's hashes, and the fresh build against the tracked files.
Exit code 0 = everything matches.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import subprocess
import sys
import tempfile

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.v7 import compile_shaders_v7 as build                                                    # noqa: E402

SHADERS = pathlib.Path(build.V7_SHADER_DIR)
SPV = pathlib.Path(build.V7_SPV_DIR)
MANIFEST = SPV / "MANIFEST.txt"
SPV_ROW = re.compile(r"^([0-9a-f]{64})\s+(\d+)\s+(\S+\.spv)\b")
SOURCE_ROW = re.compile(r"^source ([0-9a-f]{64})\s+(\d+)\s+(\S+)$")


def modules() -> list:
    """(output file name, source file name, macros) of every tracked compute module."""
    plain = [(f"{path.name}.spv", path.name, ()) for path in sorted(SHADERS.glob("*.comp"))
             if not path.name.startswith("_")]
    variants = [(f"{name}.comp.spv", source, tuple(macros)) for name, source, macros in build.SHADER_VARIANTS]
    return plain + variants


def sources() -> list:
    return sorted(path for path in SHADERS.iterdir() if path.suffix in (".comp", ".glsl"))


def digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fresh_build() -> tuple:
    """(identical count, the files whose tracked bytes differ from the fresh build)."""
    differing = []
    with tempfile.TemporaryDirectory() as temporary:
        for output, source, macros in modules():
            target = pathlib.Path(temporary) / output
            result = subprocess.run(build.glslc_command(str(SHADERS / source), str(target), macros),
                                    capture_output=True, text=True)
            if result.returncode != 0:
                differing.append(f"{output}: glslc failed: {result.stderr.strip()[:200]}")
            elif not (SPV / output).exists() or (SPV / output).read_bytes() != target.read_bytes():
                differing.append(output)
    return len(modules()) - len(differing), differing


def write(arguments) -> int:
    identical, differing = fresh_build()
    if differing:
        print(f"[manifest] tracked SPIR-V differs from the fresh build: {differing}")
        return 1
    text = MANIFEST.read_text(encoding="utf-8")
    header = text.split("\ncheck:", 1)[0].rstrip("\n")
    note = pathlib.Path(arguments.note_file).read_text(encoding="utf-8").rstrip("\n") if arguments.note_file else ""
    lines = [header]
    if note:
        lines.append(note)
    lines.append(f"check: every SPIR-V file below byte-identical to a fresh build with the compiler above "
                 f"({identical} of {len(modules())}; experiment/wall_crossing/spirv_manifest.py check), every source "
                 "file's sha256 as listed in the source table")
    if arguments.base:
        base = pathlib.Path(arguments.base).resolve() / "experiment" / "v7" / "shaders" / "spv"
        names = sorted({path.name for path in base.glob("*.spv")} | {path.name for path in SPV.glob("*.spv")})
        groups = {"identical": [], "changed": [], "new": [], "gone": []}
        for name in names:
            if not (base / name).exists():
                groups["new"].append(name)
            elif not (SPV / name).exists():
                groups["gone"].append(name)
            elif (base / name).read_bytes() == (SPV / name).read_bytes():
                groups["identical"].append(name)
            else:
                groups["changed"].append(name)
        # the MICROPOLAR builds (<module>_micropolar, micropolar.glsl) are a class of their own: no case without
        # physics.micropolar loads one, so a change of theirs is not a change of a simple / adami module
        non_crossing_changed = [name for name in groups["changed"]
                                if "wall_crossing" not in name and "_micropolar" not in name]
        micropolar_changed = [name for name in groups["changed"] if "_micropolar" in name]
        lines.append(f"against {arguments.base_label}: {len(groups['identical'])} files byte-identical "
                     f"({len([n for n in groups['identical'] if 'wall_crossing' not in n])} of them every simple / "
                     f"adami module: {'all identical' if not non_crossing_changed else 'CHANGED: ' + ', '.join(non_crossing_changed)}), "
                     f"{len(groups['changed'])} changed ("
                     + (f"every one a MICROPOLAR build, <module>_micropolar" if len(micropolar_changed) == len(groups["changed"])
                        and groups["changed"] else f"every one a crossing build, {len(micropolar_changed)} of them "
                        "MICROPOLAR builds" if micropolar_changed else "every one a crossing build")
                     + f"), {len(groups['new'])} new, "
                     f"{len(groups['gone'])} gone")
    lines.append("scope: the tracked compute SPIR-V (spv/render/*.spv from shaders/render are not tracked) and every "
                 "*.comp / *.glsl source of experiment/v7/shaders; regenerate with any shader change.")
    lines.append("")
    lines.append("sha256                                                             bytes  file  (source)")
    source_of = {output: source for output, source, _ in modules()}
    for path in sorted(SPV.glob("*.spv")):
        lines.append(f"{digest(path)} {path.stat().st_size:8d}  {path.name}  ({source_of.get(path.name, '?')})")
    lines.append("")
    lines.append("sources (sha256, bytes, file):")
    for path in sources():
        lines.append(f"source {digest(path)} {path.stat().st_size:8d} {path.name}")
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[manifest] wrote {MANIFEST.relative_to(REPOSITORY_ROOT)}: {len(list(SPV.glob('*.spv')))} SPIR-V, "
          f"{len(sources())} sources; fresh build {identical} of {len(modules())}")
    return 0


def check(arguments) -> int:
    problems = []
    listed_spv, listed_sources = {}, {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if (match := SPV_ROW.match(line)):
            listed_spv[match.group(3)] = match.group(1)
        elif (match := SOURCE_ROW.match(line)):
            listed_sources[match.group(3)] = match.group(1)
    for path in SPV.glob("*.spv"):
        if listed_spv.get(path.name) != digest(path):
            problems.append(f"SPIR-V {path.name}: hash differs from the manifest")
    for name in set(listed_spv) - {path.name for path in SPV.glob("*.spv")}:
        problems.append(f"SPIR-V {name}: listed, missing")
    for path in sources():
        if listed_sources.get(path.name) != digest(path):
            problems.append(f"source {path.name}: hash differs from the manifest")
    identical, differing = fresh_build()
    problems += [f"fresh build: {name}" for name in differing]
    print(f"[manifest] {len(listed_spv)} SPIR-V and {len(listed_sources)} sources listed; fresh build {identical} of "
          f"{len(modules())}; problems: {len(problems)}")
    for problem in problems:
        print("  " + problem)
    return 0 if not problems else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    write_parser = commands.add_parser("write")
    write_parser.add_argument("--note-file", default=None)
    write_parser.add_argument("--base", default=None)
    write_parser.add_argument("--base-label", default="the base checkout")
    commands.add_parser("check")
    arguments = parser.parse_args()
    return {"write": write, "check": check}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
