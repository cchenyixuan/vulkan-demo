"""
general_geometry_round9.py - round 9 of claude/general_geometry_report.md (第九轮, 收尾): the default rule of
wall_layout / hole_fill / fluid_fill / fluid_relax (wall_geometry_v7.DEFAULT_RULES), two checks without code changes,
and the regression of the rule. Tables in claude/general_geometry/round9/tables/.

    python -m experiment.wall_crossing.general_geometry_round9 hydrostatic   3.1: the hexagon by the rms speed
    python -m experiment.wall_crossing.general_geometry_round9 couette       3.2: Taylor-Couette R1/h = 20, 4 + 4 runs
    python -m experiment.wall_crossing.general_geometry_round9 explicit      4.2: the cases with the old defaults written
                                                                              out, against 77caff0 (the dumps of
                                                                              logs/general_geometry/round9/regression/
                                                                              explicit.sh)
    python -m experiment.wall_crossing.general_geometry_round9 defaults      4.4: the rule on every row (full loads) and
                                                                              on partly written cases (parse + rule)
    python -m experiment.wall_crossing.general_geometry_round9 coverage      4.5: the per-state coverage tables in one
    python -m experiment.wall_crossing.general_geometry_round9 sphere        extra: the sphere at rest, lattice / rule 2
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import pathlib
import subprocess
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.wall_crossing import general_geometry_round7 as round7          # noqa: E402

ROUND = REPOSITORY_ROOT / "logs" / "general_geometry" / "round9"
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / "round9"
TABLES = FIGURES / "tables"
ROUND6 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round6"
ROUND8 = REPOSITORY_ROOT / "logs" / "general_geometry" / "round8"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ 3.1 hydrostatic
RMS_LIMIT = 1.2      # the brief: the hexagon's median rms speed at most 1.2 x the lattice's


def hydrostatic(arguments) -> int:
    lines = ["| 容器 | 组 | 次数 | \\|v\\| rms（各次） | rms 中位数 | 对点阵 | \\|v\\| 最大（各次） | 最大中位数 | 对点阵 | 判读 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    results = {}
    verdict_hexagon = None
    for geometry, (label, _) in round7.HYDROSTATIC_GEOMETRIES.items():
        groups = (("lattice", "点阵（第六轮）", [ROUND6 / "hydrostatic" / f"{geometry}_{name}" for name in ("lattice", "lattice_r2")]),
                  ("relax", "贴体 + 补洞 + flush + 松弛（第八轮）",
                   [ROUND8 / "hydrostatic" / f"{geometry}_relax_r{index}" for index in (1, 2, 3)]))
        lattice = None
        for key, group_label, paths in groups:
            runs = [run for run in (round7.hydrostatic_summary(path / "summary.json") for path in paths) if run]
            done = [run for run in runs if not run["failed"]]
            if not done:
                continue
            entry = {"runs": runs, "rms_median": float(np.median([run["rms"] for run in done])),
                     "max_median": float(np.median([run["max"] for run in done]))}
            if key == "lattice":
                lattice = entry
            results[f"{geometry}_{key}"] = entry
            rms_ratio = entry["rms_median"] / lattice["rms_median"] if lattice else None
            max_ratio = entry["max_median"] / lattice["max_median"] if lattice else None
            entry.update({"rms_ratio": rms_ratio, "max_ratio": max_ratio})
            verdict = "—"
            if key == "relax":
                passed = rms_ratio <= RMS_LIMIT
                if geometry == "hexagon":
                    verdict_hexagon = passed
                    verdict = "**过**" if passed else "**没过**"
                else:
                    verdict = f"（参考：{'≤' if passed else '>'} 1.2 倍）"
            lines.append(f"| {label} | {group_label} | {len(runs)} | "
                         + ", ".join("崩溃" if run["failed"] else f"{run['rms']:.2e}" for run in runs)
                         + f" | {entry['rms_median']:.2e} | " + ("1.00×" if key == "lattice" else f"{rms_ratio:.2f}×")
                         + " | " + ", ".join("崩溃" if run["failed"] else f"{run['max']:.2e}" for run in runs)
                         + f" | {entry['max_median']:.2e} | " + ("1.00×" if key == "lattice" else f"{max_ratio:.2f}×")
                         + f" | {verdict} |")
    lines += ["", "数据：第八轮的松弛组（每种几何 1–3 次）和第六轮的点阵组，不重跑。|g| = 10，Δx 0.004，h = 0.02，c0 = 100，"
              "从静止到 t = 10；速度以 √(gH) 为单位。rms = 末 1/5 段（t = 8–10）里各次采样的粒子 |v| 均方根的时间平均，最大 = 同一段里"
              "各次采样的最大 |v| 的最大值（hydrostatic.py 的 last_fifth）。盒中圆柱的点阵 2 次里崩了 1 次，只用跑完的那次。"
              "判读（任务书 3.1）只看正六边形：rms 中位数 ≤ 点阵的 1.2 倍；其余三种几何列作参考。"]
    write_table("hydrostatic_rms.md", lines)
    save("hydrostatic_rms.json", results)
    return 0 if verdict_hexagon else 1


# ------------------------------------------------------------------------------------------------ 3.2 Taylor-Couette
COUETTE_GROUPS = {
    "fitted": ("贴体 + standoff（第六轮的设置）",
               [(ROUND6 / "couette", "r20_fitted_r1", "第六轮"), (ROUND6 / "couette", "r20_fitted_r2", "第六轮"),
                (ROUND / "couette", "r20_fitted_r3", "第九轮"), (ROUND / "couette", "r20_fitted_r4", "第九轮")]),
    "relax": ("贴体 + 补洞 + flush + 松弛（第八轮的设置）",
              [(ROUND8 / "couette", "r20_relax_r1", "第八轮"), (ROUND8 / "couette", "r20_relax_r2", "第八轮"),
               (ROUND / "couette", "r20_relax_r3", "第九轮"), (ROUND / "couette", "r20_relax_r4", "第九轮")]),
    "lattice": ("点阵（第六轮，参照）",
                [(ROUND6 / "couette", "r20_lattice_r1", "第六轮"), (ROUND6 / "couette", "r20_lattice_r2", "第六轮")]),
}


def welch(first: np.ndarray, second: np.ndarray) -> dict:
    from scipy import stats
    result = stats.ttest_ind(first, second, equal_var=False)
    variance_first, variance_second = first.var(ddof=1) / first.size, second.var(ddof=1) / second.size
    freedom = (variance_first + variance_second) ** 2 / (variance_first ** 2 / (first.size - 1)
                                                         + variance_second ** 2 / (second.size - 1))
    return {"t": float(result.statistic), "p": float(result.pvalue), "degrees_of_freedom": float(freedom),
            "difference": float(second.mean() - first.mean())}


def couette(arguments) -> int:
    results = {}
    lines = ["| 组 | 次数 | v_θ 相对 L2（各次，×10⁻⁴） | 均值 ± 标准差（×10⁻⁴） | 力矩误差（各次） | 均值 ± 标准差 | 粒子数守恒 |",
             "|---|---|---|---|---|---|---|"]
    for key, (label, runs) in COUETTE_GROUPS.items():
        entries = []
        for root, name, round_label in runs:
            entry = round7.couette_run(root, name)
            if entry is None:
                raise FileNotFoundError(f"{root / name}: no summary.json")
            entry["round"] = round_label
            entries.append(entry)
        velocity = np.array([entry["velocity"] for entry in entries])
        torque = np.array([entry["torque"] for entry in entries])
        results[key] = {"label": label, "runs": entries, "velocity": velocity.tolist(), "torque": torque.tolist(),
                        "velocity_mean": float(velocity.mean()), "velocity_std": float(velocity.std(ddof=1)),
                        "torque_mean": float(torque.mean()), "torque_std": float(torque.std(ddof=1))}
        lines.append(f"| {label} | {len(entries)} | "
                     + ", ".join(f"{1e4 * value:.2f}（{entry['round']}）" for value, entry in zip(velocity, entries))
                     + f" | {1e4 * velocity.mean():.2f} ± {1e4 * velocity.std(ddof=1):.2f} | "
                     + ", ".join(f"{100 * value:+.3f} %" for value in torque)
                     + f" | {100 * torque.mean():+.3f} ± {100 * torque.std(ddof=1):.3f} % | "
                     + ("是" if all(entry["alive_constant"] for entry in entries) else "**否**") + " |")
    tests = {}
    for first, second in (("fitted", "relax"), ("lattice", "relax"), ("lattice", "fitted")):
        tests[f"{first}_vs_{second}"] = {
            "velocity": welch(np.array(results[first]["velocity"]), np.array(results[second]["velocity"])),
            "torque": welch(np.array(results[first]["torque"]), np.array(results[second]["torque"]))}
    lines += ["", "| 比较（Welch t 检验，双侧） | v_θ：差（后 − 前，×10⁻⁴） | t | 自由度 | p | 力矩：差 | p |",
              "|---|---|---|---|---|---|---|"]
    names = {"fitted": "贴体 + standoff", "relax": "flush + 松弛", "lattice": "点阵"}
    for pair, entry in tests.items():
        first, second = pair.split("_vs_")
        velocity, torque = entry["velocity"], entry["torque"]
        lines.append(f"| {names[first]} → {names[second]} | {1e4 * velocity['difference']:+.2f} | {velocity['t']:+.2f} | "
                     f"{velocity['degrees_of_freedom']:.1f} | {velocity['p']:.2g} | {100 * torque['difference']:+.3f} % | "
                     f"{torque['p']:.2g} |")
    lines += ["", "R1 = 0.5，R2 = 1，Re 20，R1/h = 20（h = 5Δx），c0 = 20，CFL 0.15，到 t = 40，平均 35–40，对每个粒子自己的半径（同第六、八轮）。"
              "第九轮补的 4 次在 77caff0 的工作树（`vulkan-demo-wall-crossing-r9base`）里用当时的算例文件跑，1 号卡，配对计数器开（同第六、八轮）。"
              "标准差取样本标准差（n − 1）。点阵只有第六轮的 2 次，只作参照。"]
    write_table("couette.md", lines)
    save("couette.json", {"groups": results, "tests": tests})
    return 0


# ------------------------------------------------------------------------------------------------ 4.2 explicit cases
REGRESSION = ROUND / "regression"


def explicit(arguments) -> int:
    def groups(path: pathlib.Path) -> dict:
        archive = np.load(path)
        out = {}
        for key in archive.files:
            case, field = key.split("|", 1)
            out.setdefault(case, {})[field] = archive[key]
        return out

    base, new = groups(REGRESSION / "explicit_base.npz"), groups(REGRESSION / "explicit_new.npz")
    total = same = 0
    different = []
    for case in sorted(base):
        for field, value in base[case].items():
            total += 1
            other = new.get(case, {}).get(field)
            if (other is not None and other.shape == value.shape and other.dtype == value.dtype
                    and other.tobytes() == value.tobytes()):
                same += 1
            else:
                different.append(f"{case}|{field}")
    missing = sorted(set(base) ^ set(new))
    changed = subprocess.run(["git", "diff", "--name-only", "77caff0", "--", "cases/general_geometry"],
                             cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=True).stdout.split()
    changed = sorted(path for path in changed if path.endswith("case.yaml"))
    keys = {}
    for path in changed:
        text = (REPOSITORY_ROOT / path).read_text(encoding="utf-8")
        line = next((line for line in text.splitlines() if line.startswith("# ROUND 9 ")), "")
        keys[path] = line.split("old defaults: ", 1)[-1].rstrip(";") if line else "?"
    lines = [f"| 算例（77caff0 时有格点填充的 {len(base)} 个） | 数组 | 逐字节相同 | 不同 |", "|---|---|---|---|",
             f"| 全部 | {total:,} | {same:,} | {len(different)}{'：' + ', '.join(different[:8]) if different else ''} |", "",
             f"改了的算例文件（{len(changed)} 个，都只加了注释和下列键）：", "", "| 算例 | 写上的键 |", "|---|---|"]
    lines += [f"| `{pathlib.PurePosixPath(path).parent.name}` | {keys[path]} |" for path in changed]
    lines += ["", "加载：77caff0 的代码和算例文件（工作树 r9base）对本分支的代码和算例文件，`dump_fill.py`（粒子的初始数组和壁面存储的"
              "数组）。松弛的算例加载时都重新松弛（0 号卡）。" + (f" 两边的算例集合不同：{missing}" if missing else "")]
    write_table("explicit.md", lines)
    save("explicit.json", {"cases": len(base), "arrays": total, "identical": same, "different": different,
                           "changed_files": changed})
    return 0 if same == total and not missing else 1


# ------------------------------------------------------------------------------------------------ 4.4 the rule
FULL_LOADS = (   # case, the expected rule and values (wall_layout, hole_fill, fluid_fill, fluid_relax)
    ("hydrostatic_2d_hexagon_default", 1, ("fitted", True, "flush", "on")),
    ("cavity3d_n50_rot30_walls_default", 2, ("fitted", True, "flush", "on")),
    ("hydrostatic_3d_sphere_default", 2, ("fitted", True, "flush", "on")),
    ("taylor_couette_3d_default", 3, ("lattice", True, "standoff", "off")),
    ("hydrostatic_2d_hexagon_free_surface", 4, ("lattice", True, "standoff", "off")),
    ("hydrostatic_2d_hexagon", None, ("lattice", True, "standoff", "off")),
    ("taylor_couette_3d_fitted_flush_relax", None, ("fitted", True, "flush", "on")),
)
# parse + rule only (no fill): source case, the keys written into lattice_fill, the expected rule and values
PARTIAL = (
    ("hydrostatic_2d_hexagon_default", {}, 1, ("fitted", True, "flush", "on")),
    ("hydrostatic_2d_hexagon_default", {"wall_layout": "lattice"}, 1, ("lattice", True, "standoff", "off")),
    ("hydrostatic_2d_hexagon_default", {"fluid_fill": "standoff"}, 1, ("fitted", True, "standoff", "off")),
    ("hydrostatic_2d_hexagon_default", {"fluid_relax": "off"}, 1, ("fitted", True, "flush", "off")),
    ("hydrostatic_2d_hexagon_default", {"fluid_relax": True}, 1, ("fitted", True, "flush", "on")),
    ("hydrostatic_2d_hexagon_default", {"hole_fill": False}, 1, ("fitted", False, "flush", "on")),
    ("hydrostatic_2d_hexagon_default", {"fluid_threshold": 0.5}, 1, ("fitted", True, "standoff", "off")),
    ("hydrostatic_2d_hexagon_default", {"wall_lattice": {"rotation_degrees": 0.0}}, 1,
     ("lattice", True, "standoff", "off")),
    ("hydrostatic_2d_hexagon_default", {"fluid_fill": "standoff", "fluid_relax": "on"}, None, "error"),
    ("cavity3d_n50_rot30_walls_default", {}, 2, ("fitted", True, "flush", "on")),
    ("hydrostatic_3d_sphere_default", {}, 2, ("fitted", True, "flush", "on")),
    ("taylor_couette_3d_default", {}, 3, ("lattice", True, "standoff", "off")),
    ("taylor_couette_3d_default", {"wall_layout": "fitted"}, 3, ("fitted", True, "standoff", "off")),
    ("taylor_couette_3d_default", {"tie_tolerance": 1.0e-6}, 3, ("fitted", True, "standoff", "off")),
    ("taylor_couette_3d_default", {"fluid_relax": "on"}, 3, ("lattice", True, "flush", "on")),
    ("taylor_couette_3d_default", {"wall_layout": "lattice", "hole_fill": True}, None, "error"),
    ("hydrostatic_2d_hexagon_free_surface", {}, 4, ("lattice", True, "standoff", "off")),
    ("hydrostatic_2d_hexagon_free_surface", {"wall_layout": "fitted"}, 4, ("fitted", True, "standoff", "off")),
    ("hydrostatic_2d_hexagon", {}, None, ("lattice", True, "standoff", "off")),
)


def values_of(defaults) -> tuple:
    return tuple(defaults.values[key] for key in ("wall_layout", "hole_fill", "fluid_fill", "fluid_relax"))


def word(value) -> str:
    return ("开" if value else "关") if isinstance(value, bool) else str(value)


def defaults(arguments) -> int:
    import yaml
    from experiment.v7.utils import case_loader_v7
    from experiment.v7.utils.wall_geometry_v7 import parse_wall_geometry, resolve_lattice_fill_defaults
    ok = True
    log_lines = []
    lines = ["| 算例 | 应选 | 选了 | wall_layout / hole_fill / fluid_fill / fluid_relax | 打印的一行 | 对 |",
             "|---|---|---|---|---|---|"]
    record = {"full": [], "partial": []}
    for case, rule, expected in FULL_LOADS:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            loaded = case_loader_v7.load_case_v7(CASES / case / "case.yaml")
        output = buffer.getvalue()
        log_lines += [f"===== {case}", output]
        printed = next(line for line in output.splitlines() if line.startswith("[case_loader_v7] lattice_fill"))
        decided = case_loader_v7.LAST_LATTICE_FILL["defaults"]
        geometry = loaded.numerics.wall_crossing.geometry.lattice_fill
        used = (geometry.wall_layout, geometry.hole_fill, geometry.fluid_fill, geometry.fluid_relax)
        right = decided.rule == rule and values_of(decided) == expected and used == expected
        right = right and (rule != 3 or "the fitted layout is not verified" in printed)
        right = right and (rule is not None or "the default rule not needed" in printed)
        ok &= right
        record["full"].append({"case": case, "rule": decided.rule, "values": values_of(decided), "printed": printed,
                               "right": right})
        lines.append(f"| `{case}` | {'规则 ' + str(rule) if rule else '不用规则（全写了）'} | "
                     f"{'规则 ' + str(decided.rule) if decided.rule else '不用规则'} | "
                     + " / ".join(word(value) for value in used)
                     + f" | `{printed.replace('[case_loader_v7] ', '')}` | {'是' if right else '**否**'} |")
    (REGRESSION / "defaults_loads.log").write_text("\n".join(log_lines), encoding="utf-8")
    lines += ["", "完整加载（`load_case_v7`，松弛在 `V7_FLUID_RELAX_DEVICE` 上做）；“选了”的值取自加载后的 numerics.wall_crossing.geometry，"
              "也就是填充真正用的。后两行是第一至八轮的算例（键都写了），打印“the default rule not needed”。", "",
              "只写一部分键（解析 + 规则，不填充；以本表第一列的算例为底，把列出的键写进 lattice_fill）：", "",
              "| 底 | 写的键 | 应选 | 选了 | wall_layout / hole_fill / fluid_fill / fluid_relax（来源） | 对 |",
              "|---|---|---|---|---|---|"]
    for case, written, rule, expected in PARTIAL:
        data = yaml.safe_load((CASES / case / "case.yaml").read_text(encoding="utf-8"))
        mapping = copy.deepcopy(data["numerics"]["wall_crossing"]["geometry"])
        mapping["lattice_fill"].update(written)
        dimension = int(data["physics"]["dimension"])
        spacing, support = 2.0 * float(data["physics"]["particle_radius"]), float(data["physics"]["h"])
        try:
            geometry, decided = resolve_lattice_fill_defaults(parse_wall_geometry(mapping, dimension), spacing, support)
            result = values_of(decided)
            shown = " / ".join(f"{word(value)}（{decided.sources[key]}）" for key, value in
                               zip(("wall_layout", "hole_fill", "fluid_fill", "fluid_relax"), result))
            right = expected != "error" and decided.rule == rule and result == expected
            chosen = f"规则 {decided.rule}" if decided.rule else "不用规则"
        except ValueError as error:
            result, shown, chosen = "error", f"报错：{error}", "—"
            right = expected == "error"
        ok &= right
        record["partial"].append({"case": case, "written": written, "rule": rule, "result": result, "right": right})
        lines.append(f"| `{case}` | {', '.join(f'{key}: {value}' for key, value in written.items()) or '（无）'} | "
                     f"{'报错' if expected == 'error' else ('规则 ' + str(rule) if rule else '不用规则')} | {chosen} | "
                     f"{shown} | {'是' if right else '**否**'} |")
    lines += ["", "来源：case = 算例写的；rule N = 规则第 N 行；implied by … = 由算例写的键带出（hole_fill / tie_tolerance → fitted，"
              "fluid_relax on → flush，诊断键 wall_lattice → lattice、fluid_threshold → standoff）；“rule N, with …”= 规则的那套"
              "只在它自己的壁面 / 填充下给 flush、松弛，算例改了壁面或填充时退回 standoff、off。"]
    write_table("defaults.md", lines)
    save("defaults.json", record)
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ 4.5 coverage
COVERAGE_LABELS = (("hexagon_default", "规则 1"), ("n50_3d_default", "规则 2"), ("sphere_3d_default", "规则 2（只有曲面）"),
                   ("couette_3d_default", "规则 3"), ("hexagon_free_surface", "规则 4"))


def coverage(arguments) -> int:
    """One table of the per-state tables general_geometry_regression.py coverage wrote."""
    import re
    lines = ["| 覆盖状态 | 规则 | 基准写的行 | 拆分 3 次：写的行 / 漏掉 | 只跑近壁 3 次：写的行 / 漏掉 | 各次之间 | 整个冻结评估 2 次 |",
             "|---|---|---|---|---|---|---|"]
    ok = True
    for label, rule in COVERAGE_LABELS:
        path = TABLES / f"regression_coverage_{label}.md"
        if not path.exists():
            reason = ("**做不了**：没有冻结状态（box_run 的第一个检查点在第 1,000 步，t = 0.03，那时已经丢了粒子，"
                      "box_run 不写丢了粒子的检查点；R9.5）" if label == "hexagon_free_surface" else "没有表")
            lines.append(f"| {label} | {rule} | {reason} | | | | |")
            ok = False
            continue
        rows = [line.split("|")[1:-1] for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("|")]
        reference = re.search(r"基准 ([\d,]+)", rows[0][2]).group(1)
        split, near, whole = rows[2], rows[3], rows[4]
        missing = (split[3] + "," + near[3]).replace("（", ",").replace("）", "")
        ok &= all(value.strip() in ("0", "") for value in re.split(r"[,，]", missing) if not value.strip().startswith("多出"))
        ok &= split[4].strip() == near[4].strip() == whole[4].strip() == "逐位相同"
        lines.append(f"| {label} | {rule} | {reference} | {split[2].strip()} / {split[3].strip()} | "
                     f"{near[2].strip()} / {near[3].strip()} | {split[4].strip()}、{near[4].strip()} | {whole[4].strip()} |")
    lines += ["", "冻结状态：`box_run.py` 到 t ≈ 1，1 号卡；松弛在 1 号卡（`V7_FLUID_RELAX_DEVICE=1`）。"
              "检查同第六至八轮（`general_geometry_regression.py coverage`）：基准是单管线的构建，拆分和只跑近壁的管线各 3 次，"
              "写的行必须与基准相同、各次逐位相同；整个冻结评估两次逐位相同。"]
    write_table("regression_coverage.md", lines)
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ extra: the sphere
def sphere(arguments) -> int:
    lines = ["| 球 | 设置 | 到 t | 粒子数守恒 | \\|v\\| 最大 | \\|v\\| rms | 压力误差 rms / ρgH | 离墙最小 / Δx | 梯度回退 |",
             "|---|---|---|---|---|---|---|---|---|"]
    results = {}
    for name, label in (("sphere_lattice", "点阵 + standoff（`hydrostatic_3d_sphere`，写明的旧默认）"),
                        ("sphere_default", "规则 2：贴体 + 补洞 + flush + 松弛（`hydrostatic_3d_sphere_default`）")):
        path = ROUND / "hydrostatic" / name / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        run = round7.hydrostatic_summary(path)
        results[name] = {"summary_failed": summary.get("failed"), **(run or {})}
        if run["failed"]:
            lines.append(f"| {name} | {label} | {summary.get('time', 0):.2f} | **否**（{summary.get('alive_at_last_sample'):,} / "
                         f"{summary.get('particles'):,}） | | | | | |")
            continue
        lines.append(f"| {name} | {label} | {run['time']:.1f} | 是 | {run['max']:.2e} | {run['rms']:.2e} | "
                     f"{run['pressure']:.2e} | {run['wall_distance']:+.3f} | {run['fallbacks']} |")
    lines += ["", "任务书外。R = 0.5，Δx 0.02，h = 4Δx，c0 = 100，|g| = 10，从静止到 t = 10（`hydrostatic.py`，1 号卡）；速度以 √(gH) "
              "为单位，最大、rms 取末 1/5 段，压力误差取最后一个采样。各 1 次。"]
    write_table("sphere.md", lines)
    save("sphere.json", results)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("hydrostatic", "couette", "explicit", "defaults", "coverage", "sphere"):
        commands.add_parser(name)
    arguments = parser.parse_args()
    return {"hydrostatic": hydrostatic, "couette": couette, "explicit": explicit, "defaults": defaults,
            "coverage": coverage, "sphere": sphere}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
