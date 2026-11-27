"""
general_geometry_units.py - the unit tests of the general geometry, phase 1 (claude/general_geometry_report.md 4.2).

    .venv/Scripts/python.exe -m experiment.wall_crossing.general_geometry_units [--device 1] [--points 10000]
        [--segments 100000]

nearest      utils/wall_geometry_v7.nearest_points / mirror_points (CPU, float64) on 10^4 random points outside each
             shape within h, against the closed form: 2-D the rotated box, the circle, the annulus, the 60 degree
             triangle; 3-D the rotated box, the sphere, the capped cylinder, the hemisphere (sphere and plane), and a
             cylinder cut by a tilted plane (its ellipse edge has no closed form: the reference minimises along the
             ellipse, dense sampling refined by Brent's method). Largest |x - x_ref| / L and |r' - r'_ref| / L
             (r' = 2 x - r for the walls without the fallback); the fallback count.
             GPU: the solver's x_j = r_j - (r_j - r_j') / 2 (wall_crossing_acceleration_point) from the float32 record,
             against x_ref: float32 rounding.
crossing     s* = min_k s_k over the primitives the wall lies outside of, 10^5 random segments r_i -> r_j (r_i in the
             fluid within h of the wall, r_j outside within h) per combination of primitives: CPU
             (wall_geometry_v7.crossing_parameters, float64) and GPU (the solver's wall_crossing_primitive_exit and
             wall_crossing_general_pair_geometry through shaders/_test_wall_geometry.comp, float32), against
             bisection (float64, 80 halvings) on the same (float32-rounded) end points; the GPU's n_c and depth ratio
             against the CPU's.
Writes logs/general_geometry/units/units.json and claude/general_geometry/tables/units_*.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiment.v7.utils import wall_geometry_v7 as geometry_module          # noqa: E402

OUT = REPOSITORY_ROOT / "logs" / "general_geometry" / "units"
TABLES = REPOSITORY_ROOT / "claude" / "general_geometry" / "tables"
SUPPORT = 0.05                     # h of the tests (L ~ 1)
FLOOR = 0.0025                     # the distance floor of the depth ratio (0.25 dx, dx = h / 5 ... here a constant)


def half_space(point, normal, body=0) -> dict:
    return {"type": "half_space", "point": list(point), "normal": list(normal), "body": body}


def make(primitives: list, dimension: int) -> geometry_module.WallGeometry:
    return geometry_module.parse_wall_geometry({"primitives": primitives, "bodies": [{}, {"velocity": [1, 0, 0]}]},
                                               dimension)


def rotated_box(half_width: float, dimension: int, rotation: np.ndarray) -> list:
    primitives = []
    for axis in range(dimension):
        for side in (-1.0, 1.0):
            point = np.zeros(3)
            point[axis] = side * half_width
            normal = np.zeros(3)
            normal[axis] = -side
            primitives.append(half_space(rotation @ point, rotation @ normal))
    return primitives


def nearest_on_segment(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    direction = end - start
    t = np.clip(((points - start) @ direction) / (direction @ direction), 0.0, 1.0)
    return start + t[:, None] * direction


def ellipse_edge_reference(points: np.ndarray, radius: float, plane_point: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """The nearest point of the curve {|(x, y)| = R, n . (x - p) = 0} (a cylinder about z cut by a plane) to every
    point: dense sampling of the angle, then the root of the stationarity condition (E(a) - r) . E'(a) = 0 by Brent's
    method on the bracket around the best sample (scipy brentq; a minimisation of |E - r|^2 resolves the angle to
    sqrt(eps) only)."""
    from scipy.optimize import brentq

    slope_x, slope_y = normal[0] / normal[2], normal[1] / normal[2]

    def curve(angle):
        x, y = radius * math.cos(angle), radius * math.sin(angle)
        z = plane_point[2] - slope_x * (x - plane_point[0]) - slope_y * (y - plane_point[1])
        return np.array([x, y, z])

    def tangent(angle):
        dx, dy = -radius * math.sin(angle), radius * math.cos(angle)
        return np.array([dx, dy, -slope_x * dx - slope_y * dy])

    angles = np.linspace(-math.pi, math.pi, 1441)
    samples = np.array([curve(angle) for angle in angles])
    out = np.empty_like(points)
    for row, point in enumerate(points):
        distance = ((samples - point) ** 2).sum(axis=1)
        best = int(np.argmin(distance))
        stationary = lambda angle: float((curve(angle) - point) @ tangent(angle))
        low, high = angles[best] - (angles[1] - angles[0]), angles[best] + (angles[1] - angles[0])
        if stationary(low) * stationary(high) < 0.0:
            out[row] = curve(brentq(stationary, low, high, xtol=1e-15, rtol=8.9e-16, maxiter=200))
        else:
            out[row] = samples[best]
    return out


def shapes() -> dict:
    """name -> (geometry, sampling box (lower, upper), closed-form nearest point function, length scale L)."""
    turn_2d = geometry_module.rotation_matrix(30.0)
    turn_3d = geometry_module.rotation_matrix(30.0, (1.0, 1.0, 1.0))
    sqrt3 = math.sqrt(3.0)
    triangle = [np.array([-0.5, -sqrt3 / 6.0, 0.0]), np.array([0.5, -sqrt3 / 6.0, 0.0]), np.array([0.0, sqrt3 / 3.0, 0.0])]
    triangle_primitives = []
    for index in range(3):
        start, end = triangle[index], triangle[(index + 1) % 3]
        tangent = end - start
        triangle_primitives.append(half_space(start, [-tangent[1], tangent[0], 0.0]))
    tilt = np.array([0.3, -0.2, 1.0]) / np.linalg.norm([0.3, -0.2, 1.0])
    result = {
        "2-D rotated box": (make(rotated_box(0.5, 2, turn_2d), 2), (-0.85, 0.85),
                            lambda r: np.clip(r @ turn_2d, -0.5, 0.5) @ turn_2d.T, 2.0),
        "2-D circle": (make([{"type": "circle", "centre": [0, 0], "radius": 0.5}], 2), (-0.65, 0.65),
                       lambda r: 0.5 * r / np.linalg.norm(r, axis=1)[:, None], 1.0),
        "2-D annulus": (make([{"type": "circle", "centre": [0, 0], "radius": 0.5, "fluid": "outside", "body": 1},
                              {"type": "circle", "centre": [0, 0], "radius": 1.0}], 2), (-1.15, 1.15),
                        lambda r: np.where(np.linalg.norm(r, axis=1)[:, None] < 0.75, 0.5, 1.0) * r
                        / np.linalg.norm(r, axis=1)[:, None], 2.0),
        "2-D 60 degree triangle": (make(triangle_primitives, 2), (-0.7, 0.75),
                                   lambda r: _triangle_nearest(r, triangle), 1.0),
        "3-D rotated box": (make(rotated_box(0.5, 3, turn_3d), 3), (-1.0, 1.0),
                            lambda r: np.clip(r @ turn_3d, -0.5, 0.5) @ turn_3d.T, math.sqrt(3.0)),
        "3-D sphere": (make([{"type": "sphere", "centre": [0, 0, 0], "radius": 0.5}], 3), (-0.65, 0.65),
                       lambda r: 0.5 * r / np.linalg.norm(r, axis=1)[:, None], 1.0),
        "3-D capped cylinder": (make([{"type": "cylinder", "centre": [0, 0, 0], "axis": [0, 0, 1], "radius": 0.5},
                                      half_space([0, 0, -0.4], [0, 0, 1]), half_space([0, 0, 0.4], [0, 0, -1])], 3),
                                (-0.65, 0.65), lambda r: _capped_cylinder_nearest(r, 0.5, 0.4), 1.3),
        "3-D hemisphere": (make([{"type": "sphere", "centre": [0, 0, 0], "radius": 0.5},
                                 half_space([0, 0, 0], [0, 0, 1])], 3), (-0.65, 0.65),
                           lambda r: _hemisphere_nearest(r, 0.5), 1.0),
        "3-D cylinder cut by a tilted plane": (
            make([{"type": "cylinder", "centre": [0, 0, 0], "axis": [0, 0, 1], "radius": 0.5},
                  half_space([0, 0, -0.1], tilt), half_space([0, 0, 0.45], [0, 0, -1])], 3), (-0.65, 0.65),
            lambda r: _cut_cylinder_nearest(r, 0.5, np.array([0, 0, -0.1]), tilt, 0.45), 1.3),
    }
    return result


def _triangle_nearest(points: np.ndarray, vertices: list) -> np.ndarray:
    candidates = np.stack([nearest_on_segment(points, vertices[k], vertices[(k + 1) % 3]) for k in range(3)], axis=1)
    distance = np.linalg.norm(candidates - points[:, None, :], axis=2)
    return candidates[np.arange(points.shape[0]), distance.argmin(axis=1)]


def _capped_cylinder_nearest(points: np.ndarray, radius: float, half_height: float) -> np.ndarray:
    radial = np.linalg.norm(points[:, :2], axis=1)
    scale = np.minimum(radial, radius) / np.maximum(radial, 1e-300)
    return np.column_stack([points[:, 0] * scale, points[:, 1] * scale, np.clip(points[:, 2], -half_height, half_height)])


def _hemisphere_nearest(points: np.ndarray, radius: float) -> np.ndarray:
    out = radius * points / np.linalg.norm(points, axis=1)[:, None]
    below = points[:, 2] < 0.0
    radial = np.linalg.norm(points[below, :2], axis=1)
    scale = np.minimum(radial, radius) / np.maximum(radial, 1e-300)
    out[below] = np.column_stack([points[below, 0] * scale, points[below, 1] * scale, np.zeros(below.sum())])
    return out


def _cut_cylinder_nearest(points: np.ndarray, radius: float, plane_point: np.ndarray, normal: np.ndarray,
                          top: float) -> np.ndarray:
    """Cylinder |(x, y)| <= R, n . (x - p) >= 0, z <= top: the nearest of the feasible candidates (the cylinder
    surface, the tilted plane, the top plane, the two edge curves: the ellipse by minimisation, the top circle in
    closed form)."""
    def feasible(candidate):
        return ((np.linalg.norm(candidate[:, :2], axis=1) <= radius + 1e-12)
                & ((candidate - plane_point) @ normal >= -1e-12) & (candidate[:, 2] <= top + 1e-12))
    candidates = []
    radial = np.linalg.norm(points[:, :2], axis=1)
    candidates.append(np.column_stack([radius * points[:, :2] / radial[:, None], points[:, 2]]))
    candidates.append(points - np.outer((points - plane_point) @ normal, normal))
    candidates.append(np.column_stack([points[:, :2], np.full(points.shape[0], top)]))
    candidates.append(ellipse_edge_reference(points, radius, plane_point, normal))
    candidates.append(np.column_stack([radius * points[:, :2] / radial[:, None], np.full(points.shape[0], top)]))
    best = np.full_like(points, np.nan)
    best_distance = np.full(points.shape[0], np.inf)
    for candidate in candidates:
        ok = feasible(candidate)
        distance = np.linalg.norm(candidate - points, axis=1)
        better = ok & (distance < best_distance)
        best[better] = candidate[better]
        best_distance[better] = distance[better]
    return best


def sample_outside(geometry, low: float, high: float, count: int, reach: float, rng) -> np.ndarray:
    dimension = geometry.dimension
    chosen = []
    total = 0
    while total < count:
        batch = rng.uniform(low, high, size=(200000, 3))
        if dimension == 2:
            batch[:, 2] = 0.0
        value = geometry_module.minimum_primitive_distance(geometry, batch)
        keep = batch[(value < -1e-6) & (value > -reach)]
        chosen.append(keep)
        total += keep.shape[0]
    return np.concatenate(chosen)[:count]


# ------------------------------------------------------------------------------------------------ GPU harness
class GeometryKernel:
    """shaders/_test_wall_geometry.comp on one device: the primitive table at set 1 binding 12, the segments at 30,
    the results at 31; spec consts 30 (dimension), 121 (the distance floor), 143 = 1."""

    def __init__(self, device: int):
        os.environ.setdefault("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation")
        from experiment.v7 import compile_shaders_v7
        from experiment.v7.utils.vulkan_context_v7 import VulkanContextV7
        self.vk = __import__("vulkan")
        shader_directory = pathlib.Path(compile_shaders_v7.V7_SHADER_DIR)
        self.temporary = tempfile.TemporaryDirectory()
        self.spirv_path = pathlib.Path(self.temporary.name) / "test_wall_geometry.spv"
        result = subprocess.run([compile_shaders_v7.GLSLC, "--target-env=vulkan1.2", "-O", "-I", str(shader_directory),
                                 str(shader_directory / "_test_wall_geometry.comp"), "-o", str(self.spirv_path)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"glslc: {result.stderr}")
        self.context = VulkanContextV7.create(device_index=device, enable_validation=False,
                                              application_name="general_geometry_units")

    def _buffer(self, size: int, data: bytes | None = None):
        vk = self.vk
        device = self.context.device
        handle = vk.vkCreateBuffer(device, vk.VkBufferCreateInfo(size=size, usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                                 sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE), None)
        requirements = vk.vkGetBufferMemoryRequirements(device, handle)
        type_index = self.context.find_memory_type(requirements.memoryTypeBits, vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                                   | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        memory = vk.vkAllocateMemory(device, vk.VkMemoryAllocateInfo(allocationSize=requirements.size,
                                                                     memoryTypeIndex=type_index), None)
        vk.vkBindBufferMemory(device, handle, memory, 0)
        if data is not None:
            mapped = vk.vkMapMemory(device, memory, 0, size, 0)
            np.frombuffer(mapped, dtype=np.uint8, count=size)[:] = np.frombuffer(data, dtype=np.uint8)
            vk.vkUnmapMemory(device, memory)
        return handle, memory

    def run(self, primitive_table: np.ndarray, segments: np.ndarray, dimension: int, floor: float) -> np.ndarray:
        """segments (N, 2, 4) float32 -> results (N, 3, 4) float32."""
        vk = self.vk
        device = self.context.device
        count = segments.shape[0]
        planes = self._buffer(primitive_table.nbytes, primitive_table.astype(np.float32).tobytes())
        inputs = self._buffer(segments.nbytes, np.ascontiguousarray(segments, dtype=np.float32).tobytes())
        result_size = count * 3 * 16
        outputs = self._buffer(result_size)
        bindings = [vk.VkDescriptorSetLayoutBinding(binding=binding, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                    descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT)
                    for binding in (12, 30, 31)]
        empty_layout = vk.vkCreateDescriptorSetLayout(device, vk.VkDescriptorSetLayoutCreateInfo(bindingCount=0), None)
        set_layout = vk.vkCreateDescriptorSetLayout(device, vk.VkDescriptorSetLayoutCreateInfo(
            bindingCount=len(bindings), pBindings=bindings), None)
        pipeline_layout = vk.vkCreatePipelineLayout(device, vk.VkPipelineLayoutCreateInfo(
            setLayoutCount=2, pSetLayouts=[empty_layout, set_layout]), None)
        code = self.spirv_path.read_bytes()
        module = vk.vkCreateShaderModule(device, vk.VkShaderModuleCreateInfo(codeSize=len(code), pCode=code), None)
        import struct
        entries = [(30, struct.pack("<I", dimension)), (121, struct.pack("<f", floor)), (143, struct.pack("<I", 1))]
        blob = b"".join(value for _, value in entries)
        map_entries = [vk.VkSpecializationMapEntry(constantID=constant, offset=4 * index, size=4)
                       for index, (constant, _) in enumerate(entries)]
        data = vk.ffi.new("uint8_t[]", blob)
        specialization = vk.VkSpecializationInfo(mapEntryCount=len(map_entries), pMapEntries=map_entries,
                                                 dataSize=len(blob), pData=data)
        stage = vk.VkPipelineShaderStageCreateInfo(stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=module, pName="main",
                                                   pSpecializationInfo=specialization)
        pipeline = vk.vkCreateComputePipelines(device, None, 1, [vk.VkComputePipelineCreateInfo(
            stage=stage, layout=pipeline_layout)], None)[0]
        pool = vk.vkCreateDescriptorPool(device, vk.VkDescriptorPoolCreateInfo(
            maxSets=1, poolSizeCount=1, pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=3)]), None)
        descriptor_set = vk.vkAllocateDescriptorSets(device, vk.VkDescriptorSetAllocateInfo(
            descriptorPool=pool, descriptorSetCount=1, pSetLayouts=[set_layout]))[0]
        writes = []
        for binding, (handle, _), size in ((12, planes, primitive_table.nbytes), (30, inputs, segments.nbytes),
                                           (31, outputs, result_size)):
            writes.append(vk.VkWriteDescriptorSet(dstSet=descriptor_set, dstBinding=binding, descriptorCount=1,
                                                  descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                  pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=handle, offset=0,
                                                                                         range=size)]))
        vk.vkUpdateDescriptorSets(device, len(writes), writes, 0, None)
        command = vk.vkAllocateCommandBuffers(device, vk.VkCommandBufferAllocateInfo(
            commandPool=self.context.command_pool, level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1))[0]
        vk.vkBeginCommandBuffer(command, vk.VkCommandBufferBeginInfo(
            flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
        vk.vkCmdBindPipeline(command, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)
        vk.vkCmdBindDescriptorSets(command, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 1, 1,
                                   [descriptor_set], 0, None)
        vk.vkCmdDispatch(command, (count + 63) // 64, 1, 1)
        vk.vkEndCommandBuffer(command)
        self.context.submit_and_wait(command)
        mapped = vk.vkMapMemory(device, outputs[1], 0, result_size, 0)
        results = np.frombuffer(mapped, dtype=np.float32, count=count * 12).copy().reshape(count, 3, 4)
        vk.vkUnmapMemory(device, outputs[1])
        vk.vkFreeCommandBuffers(device, self.context.command_pool, 1, [command])
        vk.vkDestroyDescriptorPool(device, pool, None)
        vk.vkDestroyPipeline(device, pipeline, None)
        vk.vkDestroyShaderModule(device, module, None)
        vk.vkDestroyPipelineLayout(device, pipeline_layout, None)
        vk.vkDestroyDescriptorSetLayout(device, set_layout, None)
        vk.vkDestroyDescriptorSetLayout(device, empty_layout, None)
        for handle, memory in (planes, inputs, outputs):
            vk.vkDestroyBuffer(device, handle, None)
            vk.vkFreeMemory(device, memory, None)
        return results

    def close(self):
        self.context.destroy()
        self.temporary.cleanup()


# ------------------------------------------------------------------------------------------------ the tests
def nearest_tests(points: int, kernel, rng) -> dict:
    results = {}
    for name, (geometry, (low, high), closed_form, scale) in shapes().items():
        positions = sample_outside(geometry, low, high, points, SUPPORT, rng)
        reference = closed_form(positions)
        reference_distance = np.linalg.norm(reference - positions, axis=1)
        inside = reference_distance < SUPPORT                      # within h of Omega (the walls)
        positions, reference = positions[inside], reference[inside]
        mirror = geometry_module.mirror_points(geometry, positions, reach=SUPPORT, scale=scale)
        error = np.linalg.norm(mirror.nearest - reference, axis=1).max() / scale
        good = ~mirror.fallback
        mirror_error = (np.linalg.norm(mirror.mirror[good] - (2.0 * reference[good] - positions[good]), axis=1).max()
                        / scale) if good.any() else 0.0
        entry = {"points": int(positions.shape[0]), "nearest_error_over_L": float(error),
                 "mirror_error_over_L": float(mirror_error), "fallback": int(mirror.fallback.sum()),
                 "dimension": geometry.dimension}
        if kernel is not None:
            # the solver's x_j from the float32 record: r_j (float32) and r_j - r_j' (float32)
            wall32 = positions.astype(np.float32)
            stored = (wall32.astype(np.float64) - mirror.mirror).astype(np.float32)
            segments = np.zeros((positions.shape[0], 2, 4), dtype=np.float32)
            segments[:, 0, :3] = stored
            segments[:, 0, 3] = np.array([0x3FFFF], dtype=np.uint32).view(np.float32)[0]
            segments[:, 1, :3] = wall32
            out = kernel.run(geometry_module.primitive_table(geometry), segments, geometry.dimension, FLOOR)
            gpu_point = out[:, 2, :3].astype(np.float64)
            entry["gpu_nearest_error_over_L"] = float(np.linalg.norm(gpu_point[good] - reference[good], axis=1).max()
                                                      / scale) if good.any() else 0.0
        results[name] = entry
        print(f"[units] nearest {name}: {entry}", flush=True)
    return results


COMBINATIONS_2D = {
    "line": [half_space([0, 0, 0], [0, 1, 0])],
    "line + line (90 degree corner)": [half_space([0, 0, 0], [0, 1, 0]), half_space([0, 0, 0], [1, 0, 0])],
    "line + line (60 degree corner)": [half_space([0, 0, 0], [0, 1, 0]),
                                       half_space([0, 0, 0], [math.sin(math.radians(60)), -math.cos(math.radians(60)), 0])],
    "circle, fluid inside": [{"type": "circle", "centre": [0, 0], "radius": 0.5}],
    "circle, fluid outside": [{"type": "circle", "centre": [0, 0], "radius": 0.5, "fluid": "outside"}],
    "annulus (two circles)": [{"type": "circle", "centre": [0, 0], "radius": 0.5, "fluid": "outside"},
                              {"type": "circle", "centre": [0, 0], "radius": 1.0}],
    "line + circle": [{"type": "circle", "centre": [0, 0], "radius": 0.5}, half_space([0, -0.2, 0], [0, 1, 0])],
}
COMBINATIONS_3D = {
    "plane": [half_space([0, 0, 0], [0, 0, 1])],
    "three planes (corner)": [half_space([0, 0, 0], [1, 0, 0]), half_space([0, 0, 0], [0, 1, 0]),
                              half_space([0, 0, 0], [0, 0, 1])],
    "cylinder, fluid inside": [{"type": "cylinder", "centre": [0, 0, 0], "axis": [0.2, 0.3, 1.0], "radius": 0.5}],
    "cylinder, fluid outside": [{"type": "cylinder", "centre": [0, 0, 0], "axis": [0.2, 0.3, 1.0], "radius": 0.5,
                                 "fluid": "outside"}],
    "sphere, fluid inside": [{"type": "sphere", "centre": [0, 0, 0], "radius": 0.5}],
    "sphere, fluid outside": [{"type": "sphere", "centre": [0, 0, 0], "radius": 0.5, "fluid": "outside"}],
    "cylinder + plane": [{"type": "cylinder", "centre": [0, 0, 0], "axis": [0, 0, 1], "radius": 0.5},
                         half_space([0, 0, 0], [0.3, 0, 1])],
    "sphere + plane": [{"type": "sphere", "centre": [0, 0, 0], "radius": 0.5}, half_space([0, 0, 0.1], [0, 0, 1])],
}


def crossing_tests(segments: int, kernel, rng) -> dict:
    results = {}
    for dimension, combinations in ((2, COMBINATIONS_2D), (3, COMBINATIONS_3D)):
        for name, primitives in combinations.items():
            geometry = make(primitives, dimension)
            starts, ends = [], []
            total = 0
            while total < segments:
                batch = rng.uniform(-1.2, 1.2, size=(400000, 3))
                if dimension == 2:
                    batch[:, 2] = 0.0
                value = geometry_module.minimum_primitive_distance(geometry, batch)
                fluid = batch[(value > 0.0) & (value < SUPPORT)]
                step = rng.normal(size=fluid.shape)
                if dimension == 2:
                    step[:, 2] = 0.0
                step *= (rng.uniform(0.05, 1.0, size=fluid.shape[0]) * SUPPORT
                         / np.linalg.norm(step, axis=1))[:, None]
                wall = fluid + step
                wall_value = geometry_module.minimum_primitive_distance(geometry, wall)
                keep = wall_value < -1e-7
                starts.append(fluid[keep])
                ends.append(wall[keep])
                total += int(keep.sum())
            start = np.concatenate(starts)[:segments].astype(np.float32).astype(np.float64)
            end = np.concatenate(ends)[:segments].astype(np.float32).astype(np.float64)
            outside = geometry_module.membership(geometry, end) < 0.0
            keep = outside.any(axis=1) & (geometry_module.minimum_primitive_distance(geometry, start) > 0.0)
            start, end, outside = start[keep], end[keep], outside[keep]
            lists = [list(np.flatnonzero(row))[:3] for row in outside]
            cpu = geometry_module.crossing_parameters(geometry, start, end, lists, FLOOR)
            # the reference: bisection on min over the wall's primitives of sigma_k along the segment
            low = np.zeros(start.shape[0])
            high = np.ones(start.shape[0])
            mask = np.zeros((start.shape[0], len(geometry.primitives)), dtype=bool)
            for row, items in enumerate(lists):
                mask[row, items] = True
            segment = end - start
            for _ in range(80):
                middle = 0.5 * (low + high)
                values = geometry_module.membership(geometry, start + middle[:, None] * segment)
                inside = np.where(mask, values, np.inf).min(axis=1) > 0.0
                low = np.where(inside, middle, low)
                high = np.where(inside, high, middle)
            reference = 0.5 * (low + high)
            entry = {"dimension": dimension, "segments": int(start.shape[0]),
                     "cpu_error": float(np.abs(cpu["exact"] - reference).max())}
            if kernel is not None:
                packed = np.zeros((start.shape[0], 2, 4), dtype=np.float32)
                packed[:, 0, :3] = start
                packed[:, 1, :3] = end
                ids = np.array([sum(int(item) << (6 * slot) for slot, item in enumerate(items))
                                | sum(63 << (6 * slot) for slot in range(len(items), 3)) for items in lists],
                               dtype=np.uint32)
                packed[:, 0, 3] = ids.view(np.float32)
                out = kernel.run(geometry_module.primitive_table(geometry), packed, dimension, FLOOR)
                gpu_s = out[:, 1, 3].astype(np.float64)
                length = np.linalg.norm(segment, axis=1)
                ulp = np.abs(start).max(axis=1) * 2.0 ** -23
                normal_length = np.abs((segment * cpu["normal"]).sum(axis=1))          # L_n
                # what the solver uses of s*: phi_e = s* L_n (and d_e = L_n - phi_e); its error in units of the end
                # points' float32 ulp, and against the conditioning: the segment's angle to the wall (L_n / |r_j - r_i|)
                inward_error = np.abs(gpu_s - reference) * normal_length / ulp
                grazing = normal_length / length
                entry.update({"gpu_inward_error_over_ulp": float(inward_error.max()),
                              "gpu_inward_error_over_ulp_p99": float(np.percentile(inward_error, 99)),
                              "gpu_error_where_cosine_above_0p1": float(
                                  np.abs(gpu_s - reference)[grazing > 0.1].max()) if (grazing > 0.1).any() else 0.0})
                entry.update({"gpu_error": float(np.abs(gpu_s - reference).max()),
                              "gpu_error_p99": float(np.percentile(np.abs(gpu_s - reference), 99)),
                              # the position error of x_c the s error amounts to, over the segment's float32 ulp
                              "gpu_position_error_over_ulp": float((np.abs(gpu_s - reference) * length
                                                                    / (np.abs(start).max(axis=1) * 2.0 ** -23)).max()),
                              "gpu_normal_error": float(np.linalg.norm(out[:, 0, :3] - cpu["normal"], axis=1).max()),
                              "gpu_depth_ratio_relative_error": float(np.percentile(
                                  np.abs(out[:, 0, 3] - cpu["depth_ratio"]) / np.maximum(cpu["depth_ratio"], 1e-3),
                                  99.9)),
                              "gpu_crossing_point_error": float(np.linalg.norm(out[:, 1, :3] - cpu["crossing_point"],
                                                                               axis=1).max())})
                # round 2, section 2: fluid particles already on the solid side (-2 floor < sigma < 0) against walls
                # deeper than them: the solid-side branch (phi = sigma_k(r_i) < 0, d = -sigma_k(r_j)); GPU against the
                # float64 model, the coefficient's bound 1 + h / floor
                solid_starts, solid_ends = [], []
                while sum(item.shape[0] for item in solid_starts) < segments // 10:
                    batch = rng.uniform(-1.2, 1.2, size=(400000, 3))
                    if dimension == 2:
                        batch[:, 2] = 0.0
                    value = geometry_module.minimum_primitive_distance(geometry, batch)
                    near = batch[(value > -2.0 * FLOOR) & (value < 0.0)]
                    step = rng.normal(size=near.shape)
                    if dimension == 2:
                        step[:, 2] = 0.0
                    step *= (rng.uniform(0.05, 1.0, size=near.shape[0]) * SUPPORT / np.linalg.norm(step, axis=1))[:, None]
                    wall = near + step
                    wall_value = geometry_module.minimum_primitive_distance(geometry, wall)
                    keep = (wall_value < -1e-7) & (wall_value > -SUPPORT)
                    solid_starts.append(near[keep])
                    solid_ends.append(wall[keep])
                solid_start = np.concatenate(solid_starts)[:segments // 10].astype(np.float32).astype(np.float64)
                solid_end = np.concatenate(solid_ends)[:segments // 10].astype(np.float32).astype(np.float64)
                solid_outside = geometry_module.membership(geometry, solid_end) < 0.0
                solid_lists = [list(np.flatnonzero(row))[:3] for row in solid_outside]
                solid_cpu = geometry_module.crossing_parameters(geometry, solid_start, solid_end, solid_lists, FLOOR)
                solid_packed = np.zeros((solid_start.shape[0], 2, 4), dtype=np.float32)
                solid_packed[:, 0, :3] = solid_start
                solid_packed[:, 1, :3] = solid_end
                solid_ids = np.array([sum(int(item) << (6 * slot) for slot, item in enumerate(items))
                                      | sum(63 << (6 * slot) for slot in range(len(items), 3)) for items in solid_lists],
                                     dtype=np.uint32)
                solid_packed[:, 0, 3] = solid_ids.view(np.float32)
                solid_out = kernel.run(geometry_module.primitive_table(geometry), solid_packed, dimension, FLOOR)
                solid_factor = 1.0 + solid_out[:, 0, 3].astype(np.float64)
                entry.update({"solid_side_segments": int(solid_start.shape[0]),
                              "solid_side_phi_negative": int((solid_cpu["phi"] < 0.0).sum()),
                              "solid_side_gpu_factor_error": float(np.abs(solid_out[:, 0, 3]
                                                                         - solid_cpu["depth_ratio"]).max()),
                              "solid_side_gpu_crossing_point_error": float(np.linalg.norm(
                                  solid_out[:, 1, :3] - solid_cpu["crossing_point"], axis=1).max()),
                              "solid_side_largest_factor": float(solid_factor.max()),
                              "solid_side_factor_bound": 1.0 + SUPPORT / FLOOR,
                              "solid_side_finite": bool(np.isfinite(solid_out).all())})
            results[name] = entry
            print(f"[units] crossing {dimension}-D {name}: {entry}", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--points", type=int, default=10000)
    parser.add_argument("--segments", type=int, default=100000)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--round2", action="store_true",
                        help="write to claude/general_geometry/round2/tables and logs/general_geometry/round2/units "
                             "(round 2's formula, with the solid-side table)")
    arguments = parser.parse_args()
    global OUT, TABLES
    if arguments.round2:
        OUT = REPOSITORY_ROOT / "logs" / "general_geometry" / "round2" / "units"
        TABLES = REPOSITORY_ROOT / "claude" / "general_geometry" / "round2" / "tables"
    rng = np.random.default_rng(20261126)
    kernel = None if arguments.cpu_only else GeometryKernel(arguments.device)
    try:
        nearest = nearest_tests(arguments.points, kernel, rng)
        crossing = crossing_tests(arguments.segments, kernel, rng)
    finally:
        if kernel is not None:
            kernel.close()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "units.json").write_text(json.dumps({"nearest": nearest, "crossing": crossing}, indent=1), encoding="utf-8")
    lines = ["| 形状 | 维数 | 点数 | 最近点误差 / L（CPU） | 镜像点误差 / L（CPU） | 回退 | x_j 误差 / L（GPU，float32 记录） |",
             "|---|---|---|---|---|---|---|"]
    for name, entry in nearest.items():
        lines.append(f"| {name} | {entry['dimension']} | {entry['points']:,} | {entry['nearest_error_over_L']:.1e} | "
                     f"{entry['mirror_error_over_L']:.1e} | {entry['fallback']:,} | "
                     f"{entry.get('gpu_nearest_error_over_L', float('nan')):.1e} |")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "units_nearest.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    lines = ["| 图元组合 | 维数 | 线段数 | s* 误差（CPU） | s* 误差（GPU，最大 / p99） | GPU，线段与壁面夹角的余弦 > 0.1 的最大 s* 误差 | GPU 的 φ_e = s* L_n 误差 / 端点 ulp（最大 / p99） | n_c 误差（GPU） | 深度比相对误差 p99.9（GPU） |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, entry in crossing.items():
        lines.append(f"| {name} | {entry['dimension']} | {entry['segments']:,} | {entry['cpu_error']:.1e} | "
                     f"{entry.get('gpu_error', float('nan')):.1e} / {entry.get('gpu_error_p99', float('nan')):.1e} | "
                     f"{entry.get('gpu_error_where_cosine_above_0p1', float('nan')):.1e} | "
                     f"{entry.get('gpu_inward_error_over_ulp', float('nan')):.1f} / "
                     f"{entry.get('gpu_inward_error_over_ulp_p99', float('nan')):.2f} | "
                     f"{entry.get('gpu_normal_error', float('nan')):.1e} | "
                     f"{entry.get('gpu_depth_ratio_relative_error', float('nan')):.1e} |")
    (TABLES / "units_crossing.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    if arguments.round2 and kernel is not None:
        lines = ["| 图元组合 | 维数 | 线段数 | φ_k* < 0 的 | GPU 深度比误差（最大，对 float64） | GPU x_c 误差（最大） | 最大系数 | 上界 1 + h/下限 | 全部有限 |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for name, entry in crossing.items():
            lines.append(f"| {name} | {entry['dimension']} | {entry['solid_side_segments']:,} | "
                         f"{entry['solid_side_phi_negative']:,} | {entry['solid_side_gpu_factor_error']:.1e} | "
                         f"{entry['solid_side_gpu_crossing_point_error']:.1e} | {entry['solid_side_largest_factor']:.3f} | "
                         f"{entry['solid_side_factor_bound']:.0f} | {'是' if entry['solid_side_finite'] else '否'} |")
        (TABLES / "units_crossing_solid_side.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print((TABLES / "units_crossing_solid_side.md").read_text(encoding="utf-8"))
    print((TABLES / "units_nearest.md").read_text(encoding="utf-8"))
    print((TABLES / "units_crossing.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
