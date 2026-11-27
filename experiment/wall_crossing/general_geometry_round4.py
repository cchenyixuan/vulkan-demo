"""
general_geometry_round4.py - the analyses of round 4 of claude/general_geometry_report.md (第四轮): the oblique-wall
deficit's two diagnostics, (a) the cavity translated against the lattice and (b) the smooth lid.

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_round4 <command>

lattice    per case (the loader, no GPU): fluid particles, empty lattice points, the fluid volume N dx^2 against the
           region's, and near each lid corner (within h of the corner point) the wall particles by their record's body
           (the lid's or the fixed walls'); the first layer of the initial lattice (the fluid particles within 1.5 dx of
           a wall, 4 dx from a corner: their distance to that wall / dx) -> tables lattice.md, corners.md
cavity     every run of (a) and (b) as the earlier rounds (general_geometry_round2.analyse_one: window 80-100, psi_min
           from the snapshots, u_min / v_max / v_min from the centre lines): (a) the deviation from Marchi et al. 2021
           and walls-only - axis-aligned against round 2's 250^2 axis-aligned mean; (b) the values and the difference
           walls-only - axis-aligned as a percentage of the axis-aligned value -> tables translated.md, smooth_lid.md,
           figure + csv
first_layer  the first layer of every run's window snapshots (the box frame after the turn back; corners out)
           -> table first_layer.md, figure first_layer.png + csv
Runs: logs/general_geometry/round4/cavity/cavity (local) and logs/general_geometry/round4/remote/cavity (500^2);
per-run analyses cached in logs/general_geometry/round4/run_analysis/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

LOCAL = REPOSITORY_ROOT / "logs" / "general_geometry" / "round4" / "cavity" / "cavity"
REMOTE = REPOSITORY_ROOT / "logs" / "general_geometry" / "round4" / "remote" / "cavity"
CACHE = REPOSITORY_ROOT / "logs" / "general_geometry" / "round4" / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry" / "round4"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"
QUANTITIES = ("psi_min", "u_min", "v_max", "v_min")
SYMBOLS = {"psi_min": "ψ_min", "u_min": "u_min", "v_max": "v_max", "v_min": "v_min"}

# the cases of the lattice statistics: name -> (label, half width of the box, degrees the walls are turned, dx, h)
LATTICE_CASES = {
    "cavity_2d_n250_box_lattice": ("轴对齐，(0, 0)", 0.502, 0.0, 0.004, 0.02),
    "cavity_2d_n250_box_lattice_translated_x1of3": ("轴对齐，(Δx/3, 0)", 0.502, 0.0, 0.004, 0.02),
    "cavity_2d_n250_rot30_walls": ("只转墙，(0, 0)", 0.502, 30.0, 0.004, 0.02),
    "cavity_2d_n250_rot30_walls_translated_x1of3": ("只转墙，(Δx/3, 0)", 0.502, 30.0, 0.004, 0.02),
    "cavity_2d_n250_rot30_walls_translated_x2of3": ("只转墙，(2Δx/3, 0)", 0.502, 30.0, 0.004, 0.02),
    "cavity_2d_n250_rot30_walls_translated_y1of2": ("只转墙，(0, Δx/2)", 0.502, 30.0, 0.004, 0.02),
    "cavity_2d_n500_box_half_spaces": ("轴对齐 500²，(0, 0)", 0.501, 0.0, 0.002, 0.01),
    "cavity_2d_n500_rot30_walls": ("只转墙 500²，(0, 0)", 0.501, 30.0, 0.002, 0.01),
}


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def turn_back(points: np.ndarray, degrees: float) -> np.ndarray:
    """Positions (N, >= 2) turned by -degrees about the origin (the box frame)."""
    angle = math.radians(-degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    out = np.array(points[:, :2], dtype=np.float64)
    return np.stack([cosine * out[:, 0] - sine * out[:, 1], sine * out[:, 0] + cosine * out[:, 1]], axis=1)


def first_layer_distances(box_positions: np.ndarray, half_width: float, spacing: float) -> np.ndarray:
    """round 2's first_layer: the distance to the nearest wall / dx of the fluid particles within 1.5 dx of a wall and
    not within 4 dx of two walls (the corners)."""
    gaps = half_width - np.abs(box_positions)
    nearest = gaps.min(axis=1)
    corner = (gaps < 4.0 * spacing).all(axis=1)
    keep = (nearest < 1.5 * spacing) & ~corner
    return nearest[keep] / spacing


def distance_summary(values: np.ndarray) -> dict:
    return {"samples": int(values.size), "median": float(np.median(values)), "p5": float(np.percentile(values, 5)),
            "p1": float(np.percentile(values, 1)), "min": float(values.min()),
            "below_floor": float((values < 0.25).mean()), "inside": float((values < 0.0).mean())}


def lattice(arguments) -> int:
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    rows = []
    corner_rows = []
    for name, (label, half_width, degrees, spacing, h) in LATTICE_CASES.items():
        path = CASES / name / "case.yaml"
        case = load_case_v7(path)
        source = case.wall_source
        geometry = case.numerics.wall_crossing.geometry
        positions = np.asarray(case.initial.positions, dtype=np.float64)[np.asarray(case.initial.material_group) == 0]
        count = positions.shape[0]
        area, area_error = geometry_module.region_volume(geometry, (-0.75, -0.75, 0.0), (0.75, 0.75, 0.0))
        empty = None
        if geometry.lattice_fill is not None:
            fill = geometry.lattice_fill
            empty = geometry_module.lattice_fill(geometry, spacing, h, fill.extent_lower, fill.extent_upper).empty_count
        box = turn_back(positions, degrees)
        initial = distance_summary(first_layer_distances(box, half_width, spacing))
        rows.append({"name": name, "label": label, "fluid": count, "walls": source.count, "area": float(area),
                     "deficit": 1.0 - count * spacing * spacing / area, "first_layer": initial, "empty": empty})
        # the lid corners (box frame (-a, a) and (a, a)) and the wall particles within h of each, by body
        walls_box = turn_back(source.positions.astype(np.float64), degrees)
        bodies = np.asarray(source.body_ids)
        for corner_name, corner in (("左上（盖子的起点）", (-half_width, half_width)),
                                    ("右上（盖子的终点）", (half_width, half_width))):
            near = np.hypot(walls_box[:, 0] - corner[0], walls_box[:, 1] - corner[1]) < h
            corner_rows.append({"name": name, "label": label, "corner": corner_name, "walls": int(near.sum()),
                                "lid": int((near & (bodies == 1)).sum()), "fixed": int((near & (bodies == 0)).sum())})
        print(f"[round4] {name}: fluid {count:,}, walls {source.count:,}, deficit {100 * rows[-1]['deficit']:.3f} %",
              flush=True)
    lines = ["| 算例 | 流体粒子 | 空点 | 壁面粒子 | N Δx² 比区域面积少 | 第一层（起始点阵）中位数 / Δx | p5 | 最小 | "
             "< 0.25Δx |", "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        layer = row["first_layer"]
        empty = "—（OBJ）" if row["empty"] is None else f"{row['empty']:,}"
        lines.append(f"| {row['label']} | {row['fluid']:,} | {empty} | {row['walls']:,} | {100 * row['deficit']:.3f} % | "
                     f"{layer['median']:.3f} | {layer['p5']:.3f} | {layer['min']:.3f} | "
                     f"{100 * layer['below_floor']:.2f} % |")
    write_table("lattice.md", lines)
    lines = ["| 算例 | 盖角 | 距角点 h 以内的壁面粒子 | 归盖子（物体 1） | 归静止墙（物体 0） |", "|---|---|---|---|---|"]
    for row in corner_rows:
        lines.append(f"| {row['label']} | {row['corner']} | {row['walls']} | {row['lid']} | {row['fixed']} |")
    write_table("corners.md", lines)
    (TABLES / "lattice.json").write_text(json.dumps({"cases": rows, "corners": corner_rows}, indent=1),
                                         encoding="utf-8")
    return 0


def run_velocity_kernel(device: int, bodies: np.ndarray, points: np.ndarray, body_ids: np.ndarray,
                        specialization: dict) -> np.ndarray:
    """shaders/_test_wall_velocity.comp (wall_crossing_body_velocity) on one device: the body table at set 1 binding
    13, the points at 30, the results at 31; spec consts from the dict. Returns (N, 3) float32."""
    import os
    import struct
    import subprocess
    import tempfile
    os.environ.setdefault("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation")
    from experiment.v7 import compile_shaders_v7
    from experiment.v7.utils.vulkan_context_v7 import VulkanContextV7
    import vulkan as vk
    shader_directory = pathlib.Path(compile_shaders_v7.V7_SHADER_DIR)
    with tempfile.TemporaryDirectory() as temporary:
        spirv_path = pathlib.Path(temporary) / "test_wall_velocity.spv"
        result = subprocess.run([compile_shaders_v7.GLSLC, "--target-env=vulkan1.2", "-O", "-I", str(shader_directory),
                                 str(shader_directory / "_test_wall_velocity.comp"), "-o", str(spirv_path)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"glslc: {result.stderr}")
        code = spirv_path.read_bytes()
    context = VulkanContextV7.create(device_index=device, enable_validation=False, application_name="round4_profile")
    device_handle = context.device
    created = []

    def buffer(size: int, data: bytes | None = None):
        handle = vk.vkCreateBuffer(device_handle, vk.VkBufferCreateInfo(
            size=size, usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE), None)
        requirements = vk.vkGetBufferMemoryRequirements(device_handle, handle)
        type_index = context.find_memory_type(requirements.memoryTypeBits, vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                              | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        memory = vk.vkAllocateMemory(device_handle, vk.VkMemoryAllocateInfo(allocationSize=requirements.size,
                                                                            memoryTypeIndex=type_index), None)
        vk.vkBindBufferMemory(device_handle, handle, memory, 0)
        if data is not None:
            mapped = vk.vkMapMemory(device_handle, memory, 0, size, 0)
            np.frombuffer(mapped, dtype=np.uint8, count=size)[:] = np.frombuffer(data, dtype=np.uint8)
            vk.vkUnmapMemory(device_handle, memory)
        created.append((handle, memory))
        return handle, memory

    count = points.shape[0]
    inputs = np.zeros((count, 4), dtype=np.float32)
    inputs[:, :3] = points
    inputs[:, 3] = np.asarray(body_ids, dtype=np.uint32).view(np.float32)
    body_buffer = buffer(bodies.nbytes, np.ascontiguousarray(bodies, dtype=np.float32).tobytes())
    point_buffer = buffer(inputs.nbytes, inputs.tobytes())
    result_size = count * 16
    result_buffer = buffer(result_size)
    bindings = [vk.VkDescriptorSetLayoutBinding(binding=binding, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT)
                for binding in (13, 30, 31)]
    empty_layout = vk.vkCreateDescriptorSetLayout(device_handle, vk.VkDescriptorSetLayoutCreateInfo(bindingCount=0), None)
    set_layout = vk.vkCreateDescriptorSetLayout(device_handle, vk.VkDescriptorSetLayoutCreateInfo(
        bindingCount=len(bindings), pBindings=bindings), None)
    pipeline_layout = vk.vkCreatePipelineLayout(device_handle, vk.VkPipelineLayoutCreateInfo(
        setLayoutCount=2, pSetLayouts=[empty_layout, set_layout]), None)
    module = vk.vkCreateShaderModule(device_handle, vk.VkShaderModuleCreateInfo(codeSize=len(code), pCode=code), None)
    entries = sorted(specialization.items())
    blob = b"".join(struct.pack("<I", value) for _, value in entries)
    map_entries = [vk.VkSpecializationMapEntry(constantID=constant, offset=4 * index, size=4)
                   for index, (constant, _) in enumerate(entries)]
    data = vk.ffi.new("uint8_t[]", blob)
    info = vk.VkSpecializationInfo(mapEntryCount=len(map_entries), pMapEntries=map_entries, dataSize=len(blob),
                                   pData=data)
    stage = vk.VkPipelineShaderStageCreateInfo(stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=module, pName="main",
                                               pSpecializationInfo=info)
    pipeline = vk.vkCreateComputePipelines(device_handle, None, 1, [vk.VkComputePipelineCreateInfo(
        stage=stage, layout=pipeline_layout)], None)[0]
    pool = vk.vkCreateDescriptorPool(device_handle, vk.VkDescriptorPoolCreateInfo(
        maxSets=1, poolSizeCount=1, pPoolSizes=[vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                                         descriptorCount=3)]), None)
    descriptor_set = vk.vkAllocateDescriptorSets(device_handle, vk.VkDescriptorSetAllocateInfo(
        descriptorPool=pool, descriptorSetCount=1, pSetLayouts=[set_layout]))[0]
    writes = [vk.VkWriteDescriptorSet(dstSet=descriptor_set, dstBinding=binding, descriptorCount=1,
                                      descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                      pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=handle, offset=0, range=size)])
              for binding, (handle, _), size in ((13, body_buffer, bodies.nbytes), (30, point_buffer, inputs.nbytes),
                                                 (31, result_buffer, result_size))]
    vk.vkUpdateDescriptorSets(device_handle, len(writes), writes, 0, None)
    command = vk.vkAllocateCommandBuffers(device_handle, vk.VkCommandBufferAllocateInfo(
        commandPool=context.command_pool, level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1))[0]
    vk.vkBeginCommandBuffer(command, vk.VkCommandBufferBeginInfo(flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
    vk.vkCmdBindPipeline(command, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)
    vk.vkCmdBindDescriptorSets(command, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 1, 1, [descriptor_set], 0,
                               None)
    vk.vkCmdDispatch(command, (count + 63) // 64, 1, 1)
    vk.vkEndCommandBuffer(command)
    context.submit_and_wait(command)
    mapped = vk.vkMapMemory(device_handle, result_buffer[1], 0, result_size, 0)
    results = np.frombuffer(mapped, dtype=np.float32, count=count * 4).copy().reshape(count, 4)[:, :3]
    vk.vkUnmapMemory(device_handle, result_buffer[1])
    vk.vkFreeCommandBuffers(device_handle, context.command_pool, 1, [command])
    vk.vkDestroyDescriptorPool(device_handle, pool, None)
    vk.vkDestroyPipeline(device_handle, pipeline, None)
    vk.vkDestroyShaderModule(device_handle, module, None)
    vk.vkDestroyPipelineLayout(device_handle, pipeline_layout, None)
    vk.vkDestroyDescriptorSetLayout(device_handle, set_layout, None)
    vk.vkDestroyDescriptorSetLayout(device_handle, empty_layout, None)
    for handle, memory in created:
        vk.vkDestroyBuffer(device_handle, handle, None)
        vk.vkFreeMemory(device_handle, memory, None)
    context.destroy()
    return results


def profile_unit(arguments) -> int:
    """The smooth lid's v_w on the GPU (the solver's wall_crossing_body_velocity, spec const 153 = 1) against the
    float64 formula (wall_geometry_v7.body_velocity), for the 250^2 axis-aligned and walls-only smooth-lid cases: points
    along the lid (s from -0.1 to 1.1) and random points within h of it, both bodies; spec const 140 = 0 (the cases'
    translation-only path) and 1 (the general body formula). Also 153 = 0 on the same table: the uniform lid."""
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils import wall_geometry_v7 as geometry_module
    rng = np.random.default_rng(4)
    lines = ["| 算例 | 特化常量 140 | 153 | 点 | 最大 \\|v_GPU − v_float64\\| | 最大 \\|f_GPU − f\\| | f 在两端（s = 0、1） | "
             "f 的最大（s = 1/2） |", "|---|---|---|---|---|---|---|---|"]
    verdicts = []
    for name, degrees, half_width in (("cavity_2d_n250_box_half_spaces_smooth_lid", 0.0, 0.502),
                                      ("cavity_2d_n250_rot30_walls_smooth_lid", 30.0, 0.502)):
        case = load_case_v7(CASES / name / "case.yaml")
        geometry = case.numerics.wall_crossing.geometry
        table = geometry_module.body_table(geometry)
        angle = math.radians(degrees)
        turn = np.array([[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0],
                         [0.0, 0.0, 1.0]])
        along = np.concatenate([np.linspace(-0.1, 1.1, 1201), [0.0, 1.0, 0.5]])
        box = np.zeros((along.size, 3))
        box[:, 0] = -half_width + 2.0 * half_width * along
        box[:, 1] = half_width
        scatter = np.zeros((4000, 3))
        scatter[:, 0] = rng.uniform(-half_width - 0.02, half_width + 0.02, 4000)
        scatter[:, 1] = half_width + rng.uniform(-0.02, 0.02, 4000)
        points = np.concatenate([box, scatter]) @ turn.T
        bodies = np.concatenate([np.ones(points.shape[0], dtype=np.uint32),
                                 np.zeros(points.shape[0], dtype=np.uint32)])
        points = np.concatenate([points, points])
        points32 = points.astype(np.float32)
        reference = geometry_module.body_velocity(geometry, bodies, points32.astype(np.float64))
        lid = geometry.bodies[1]
        speed = float(np.linalg.norm(lid.velocity))
        for motion in (0, 1):
            for profile in (1, 0):
                gpu = run_velocity_kernel(arguments.device, table, points32, bodies,
                                          {30: 2, 140: motion, 143: 1, 153: profile})
                expected = reference if profile else geometry_module.body_velocity(
                    geometry_module.WallGeometry(primitives=geometry.primitives, bodies=tuple(
                        geometry_module.Body(velocity=body.velocity) for body in geometry.bodies), dimension=2),
                    bodies, points32.astype(np.float64))
                error = float(np.abs(gpu - expected).max())
                lid_rows = bodies == 1
                factor_gpu = np.linalg.norm(gpu[lid_rows], axis=1) / speed
                factor = np.linalg.norm(expected[lid_rows], axis=1) / speed
                ends = factor_gpu[along.size - 3:along.size - 1]
                middle = float(factor_gpu[along.size - 1])
                verdicts.append(error < 1e-5)
                lines.append(f"| {name} | {motion} | {profile} | {points.shape[0]:,} | {error:.2e} | "
                             f"{float(np.abs(factor_gpu - factor).max()):.2e} | {ends[0]:.2e}, {ends[1]:.2e} | "
                             f"{middle:.7f} |")
                print(lines[-1], flush=True)
    write_table("profile_unit.md", lines)
    return 0 if all(verdicts) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("lattice", "profile_unit"))
    parser.add_argument("--device", type=int, default=1)
    arguments = parser.parse_args()
    return {"lattice": lattice, "profile_unit": profile_unit}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
