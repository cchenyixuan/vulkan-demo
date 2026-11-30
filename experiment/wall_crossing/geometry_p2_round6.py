"""
geometry_p2_round6.py - general geometry phase 2, round 6 (claude/general_geometry_phase2_report.md 第六轮): triangle
meshes, round 1. Tables and figures in claude/general_geometry_phase2/round6/.

    python -m experiment.wall_crossing.geometry_p2_round6 texture [--device 1]     G1: the texture against the exact sigma
    python -m experiment.wall_crossing.geometry_p2_round6 pairs [--device 1]       G2: s0, s1 against the exact crossing
    python -m experiment.wall_crossing.geometry_p2_round6 generation               B1: mesh against analytic generation
    python -m experiment.wall_crossing.geometry_p2_round6 registers [--device 1]   the near-wall pipelines' registers
    python -m experiment.wall_crossing.geometry_p2_round6 cavity | couette | cube  A1 / A2 / A3: the runs' tables
    python -m experiment.wall_crossing.geometry_p2_round6 rest                     B2: hexagon, torus, 3-D Taylor-Couette
    python -m experiment.wall_crossing.geometry_p2_round6 cost | dual | regression the cost table, two cards, section 4
    python -m experiment.wall_crossing.geometry_p2_round6 prism                    2.1: the prism's pressure, constraint on / off
    python -m experiment.wall_crossing.geometry_p2_round6 wall-volume              the wall-volume experiment (switches A, B)
    python -m experiment.wall_crossing.geometry_p2_round6 dual-slowdown            the two-card timing as 11.7.3 ran it

The G tests run the solver's own shader functions (shaders/_test_wall_mesh.comp includes wall_boundary.glsl's
WALL_CROSSING_MESH section) on a real device, with the texture the solver would upload.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

ROUND = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round6"
CACHE = ROUND / "run_analysis"
FIGURES = REPOSITORY_ROOT / "claude" / "general_geometry_phase2" / "round6"
TABLES = FIGURES / "tables"
CASES = REPOSITORY_ROOT / "cases" / "general_geometry"
SEED = 20261129


def write_table(name: str, lines: list) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines), flush=True)


def save(name: str, data) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


def load_case(name: str):
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    with contextlib.redirect_stdout(io.StringIO()):
        return load_case_v7(CASES / name / "case.yaml")


def case_geometry(name: str) -> tuple:
    """(geometry, h, dx, dimension) of a case, parsed without loading its particles."""
    import yaml
    from experiment.v7.utils.wall_geometry_v7 import parse_wall_geometry
    mapping = yaml.safe_load((CASES / name / "case.yaml").read_text(encoding="utf-8"))
    physics = mapping["physics"]
    dimension = int(physics["dimension"])
    geometry = parse_wall_geometry(mapping["numerics"]["wall_crossing"]["geometry"], dimension, CASES / name)
    return geometry, float(physics["h"]), 2.0 * float(physics["particle_radius"]), dimension


# ------------------------------------------------------------------------------------------------ the GPU harness
class MeshKernel:
    """shaders/_test_wall_mesh.comp on one device: the signed-distance texture at set 1 binding 15, the pairs at 30,
    the results at 31; spec consts 30 (dimension), 121 (the distance floor), 143 = 2, 154 (the levels), 155-161 (the
    texture's place and dx). The module is compiled here (glslc, the solver's flags)."""

    def __init__(self, device: int, shader: str = "_test_wall_mesh.comp"):
        os.environ.setdefault("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation")
        from experiment.v7 import compile_shaders_v7
        from experiment.v7.utils.vulkan_context_v7 import VulkanContextV7
        self.vk = __import__("vulkan")
        shader_directory = pathlib.Path(compile_shaders_v7.V7_SHADER_DIR)
        self.temporary = tempfile.TemporaryDirectory()
        self.spirv_path = pathlib.Path(self.temporary.name) / "test_wall_mesh.spv"
        result = subprocess.run([compile_shaders_v7.GLSLC, "--target-env=vulkan1.2", "-O", "-I", str(shader_directory),
                                 str(shader_directory / shader), "-o", str(self.spirv_path)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"glslc: {result.stderr}")
        self.context = VulkanContextV7.create(device_index=device, enable_validation=False,
                                              application_name="geometry_p2_round6")

    def _buffer(self, size: int, usage: int, data: bytes | None = None):
        vk = self.vk
        device = self.context.device
        handle = vk.vkCreateBuffer(device, vk.VkBufferCreateInfo(size=size, usage=usage,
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

    def _command(self):
        vk = self.vk
        command = vk.vkAllocateCommandBuffers(self.context.device, vk.VkCommandBufferAllocateInfo(
            commandPool=self.context.command_pool, level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1))[0]
        vk.vkBeginCommandBuffer(command, vk.VkCommandBufferBeginInfo(
            flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
        return command

    def _image(self, grid):
        """The grid as the solver uploads it (simulator_v7._create_signed_distance_image)."""
        vk = self.vk
        device = self.context.device
        values = np.ascontiguousarray(grid.values, dtype=np.float32)
        depth, height, width = (int(count) for count in values.shape)
        extent = vk.VkExtent3D(width=width, height=height, depth=depth)
        image = vk.vkCreateImage(device, vk.VkImageCreateInfo(
            imageType=vk.VK_IMAGE_TYPE_3D, format=vk.VK_FORMAT_R32_SFLOAT, extent=extent, mipLevels=1, arrayLayers=1,
            samples=vk.VK_SAMPLE_COUNT_1_BIT, tiling=vk.VK_IMAGE_TILING_OPTIMAL,
            usage=vk.VK_IMAGE_USAGE_SAMPLED_BIT | vk.VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE, initialLayout=vk.VK_IMAGE_LAYOUT_UNDEFINED), None)
        requirements = vk.vkGetImageMemoryRequirements(device, image)
        memory = vk.vkAllocateMemory(device, vk.VkMemoryAllocateInfo(
            allocationSize=requirements.size,
            memoryTypeIndex=self.context.find_memory_type(requirements.memoryTypeBits,
                                                          vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)), None)
        vk.vkBindImageMemory(device, image, memory, 0)
        payload = values.tobytes()
        staging = self._buffer(len(payload), vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT, payload)
        whole = vk.VkImageSubresourceRange(aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel=0, levelCount=1,
                                           baseArrayLayer=0, layerCount=1)

        def barrier(source_access, target_access, old, new):
            return vk.VkImageMemoryBarrier(srcAccessMask=source_access, dstAccessMask=target_access, oldLayout=old,
                                           newLayout=new, srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                                           dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED, image=image,
                                           subresourceRange=whole)
        command = self._command()
        vk.vkCmdPipelineBarrier(command, vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                None, 0, None, 1, [barrier(0, vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                                                           vk.VK_IMAGE_LAYOUT_UNDEFINED,
                                                           vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)])
        vk.vkCmdCopyBufferToImage(command, staging[0], image, vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, [
            vk.VkBufferImageCopy(bufferOffset=0, bufferRowLength=0, bufferImageHeight=0,
                                 imageSubresource=vk.VkImageSubresourceLayers(
                                     aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT, mipLevel=0, baseArrayLayer=0,
                                     layerCount=1),
                                 imageOffset=vk.VkOffset3D(x=0, y=0, z=0), imageExtent=extent)])
        vk.vkCmdPipelineBarrier(command, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                0, None, 0, None, 1, [barrier(vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                                                              vk.VK_ACCESS_SHADER_READ_BIT,
                                                              vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                              vk.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)])
        vk.vkEndCommandBuffer(command)
        self.context.submit_and_wait(command)
        vk.vkFreeCommandBuffers(device, self.context.command_pool, 1, [command])
        vk.vkDestroyBuffer(device, staging[0], None)
        vk.vkFreeMemory(device, staging[1], None)
        view = vk.vkCreateImageView(device, vk.VkImageViewCreateInfo(
            image=image, viewType=vk.VK_IMAGE_VIEW_TYPE_3D, format=vk.VK_FORMAT_R32_SFLOAT,
            components=vk.VkComponentMapping(r=vk.VK_COMPONENT_SWIZZLE_IDENTITY, g=vk.VK_COMPONENT_SWIZZLE_IDENTITY,
                                             b=vk.VK_COMPONENT_SWIZZLE_IDENTITY, a=vk.VK_COMPONENT_SWIZZLE_IDENTITY),
            subresourceRange=whole), None)
        sampler = vk.vkCreateSampler(device, vk.VkSamplerCreateInfo(
            magFilter=vk.VK_FILTER_LINEAR, minFilter=vk.VK_FILTER_LINEAR,
            mipmapMode=vk.VK_SAMPLER_MIPMAP_MODE_NEAREST, addressModeU=vk.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            addressModeV=vk.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            addressModeW=vk.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, mipLodBias=0.0, anisotropyEnable=vk.VK_FALSE,
            maxAnisotropy=1.0, compareEnable=vk.VK_FALSE, compareOp=vk.VK_COMPARE_OP_ALWAYS, minLod=0.0, maxLod=0.0,
            borderColor=vk.VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, unnormalizedCoordinates=vk.VK_FALSE), None)
        return image, memory, view, sampler

    def run(self, grid, pairs: np.ndarray, dimension: int, floor: float, refine: int, extra_entries: tuple = (),
            result_rows: int = 2) -> np.ndarray:
        """pairs (N, 2, 4) float32 -> results (N, 2, 4) float32 (see the shader's header). Round 7's shader
        (_test_wall_mesh_normal.comp): pairs (N, 3, 4), result_rows 3, extra_entries the spec constants 162-164 as
        (id, packed bytes)."""
        vk = self.vk
        device = self.context.device
        count = pairs.shape[0]
        image, image_memory, view, sampler = self._image(grid)
        inputs = self._buffer(pairs.nbytes, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              np.ascontiguousarray(pairs, dtype=np.float32).tobytes())
        result_size = count * result_rows * 16
        outputs = self._buffer(result_size, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
        bindings = [vk.VkDescriptorSetLayoutBinding(binding=15,
                                                    descriptorType=vk.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                    descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT)]
        bindings += [vk.VkDescriptorSetLayoutBinding(binding=binding, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                     descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT)
                     for binding in (30, 31)]
        empty_layout = vk.vkCreateDescriptorSetLayout(device, vk.VkDescriptorSetLayoutCreateInfo(bindingCount=0), None)
        set_layout = vk.vkCreateDescriptorSetLayout(device, vk.VkDescriptorSetLayoutCreateInfo(
            bindingCount=len(bindings), pBindings=bindings), None)
        pipeline_layout = vk.vkCreatePipelineLayout(device, vk.VkPipelineLayoutCreateInfo(
            setLayoutCount=2, pSetLayouts=[empty_layout, set_layout]), None)
        code = self.spirv_path.read_bytes()
        module = vk.vkCreateShaderModule(device, vk.VkShaderModuleCreateInfo(codeSize=len(code), pCode=code), None)
        origin, scale = grid.shader_origin_and_scale()
        entries = [(30, struct.pack("<I", dimension)), (121, struct.pack("<f", floor)), (143, struct.pack("<I", 2)),
                   (154, struct.pack("<I", refine))]
        entries += [(155 + axis, struct.pack("<f", float(origin[axis]))) for axis in range(3)]
        entries += [(158 + axis, struct.pack("<f", float(scale[axis]))) for axis in range(3)]
        entries += [(161, struct.pack("<f", float(grid.layer_spacing)))]
        entries += list(extra_entries)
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
            maxSets=1, poolSizeCount=2, pPoolSizes=[
                vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=2),
                vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptorCount=1)]), None)
        descriptor_set = vk.vkAllocateDescriptorSets(device, vk.VkDescriptorSetAllocateInfo(
            descriptorPool=pool, descriptorSetCount=1, pSetLayouts=[set_layout]))[0]
        writes = [vk.VkWriteDescriptorSet(
            dstSet=descriptor_set, dstBinding=15, descriptorCount=1,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            pImageInfo=[vk.VkDescriptorImageInfo(sampler=sampler, imageView=view,
                                                 imageLayout=vk.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)])]
        for binding, (handle, _), size in ((30, inputs, pairs.nbytes), (31, outputs, result_size)):
            writes.append(vk.VkWriteDescriptorSet(dstSet=descriptor_set, dstBinding=binding, descriptorCount=1,
                                                  descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                  pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=handle, offset=0,
                                                                                         range=size)]))
        vk.vkUpdateDescriptorSets(device, len(writes), writes, 0, None)
        command = self._command()
        vk.vkCmdBindPipeline(command, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)
        vk.vkCmdBindDescriptorSets(command, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 1, 1,
                                   [descriptor_set], 0, None)
        vk.vkCmdDispatch(command, (count + 63) // 64, 1, 1)
        vk.vkEndCommandBuffer(command)
        self.context.submit_and_wait(command)
        mapped = vk.vkMapMemory(device, outputs[1], 0, result_size, 0)
        results = np.frombuffer(mapped, dtype=np.float32, count=count * 4 * result_rows).copy().reshape(
            count, result_rows, 4)
        vk.vkUnmapMemory(device, outputs[1])
        vk.vkFreeCommandBuffers(device, self.context.command_pool, 1, [command])
        vk.vkDestroyDescriptorPool(device, pool, None)
        vk.vkDestroyPipeline(device, pipeline, None)
        vk.vkDestroyShaderModule(device, module, None)
        vk.vkDestroyPipelineLayout(device, pipeline_layout, None)
        vk.vkDestroyDescriptorSetLayout(device, set_layout, None)
        vk.vkDestroyDescriptorSetLayout(device, empty_layout, None)
        vk.vkDestroySampler(device, sampler, None)
        vk.vkDestroyImageView(device, view, None)
        vk.vkDestroyImage(device, image, None)
        vk.vkFreeMemory(device, image_memory, None)
        for handle, memory in (inputs, outputs):
            vk.vkDestroyBuffer(device, handle, None)
            vk.vkFreeMemory(device, memory, None)
        return results

    def sample(self, grid, points: np.ndarray, dimension: int) -> np.ndarray:
        """The texture's value at every point, as the device's linear filter gives it."""
        pairs = np.zeros((points.shape[0], 2, 4), dtype=np.float32)
        pairs[:, 0, :3] = points
        pairs[:, 1, :3] = points
        return self.run(grid, pairs, dimension, 1.0e-3, 0)[:, 1, 0].astype(np.float64)

    def close(self):
        self.context.destroy()
        self.temporary.cleanup()


# ------------------------------------------------------------------------------------------------ G1 the texture
TEXTURE_GEOMETRIES = (   # (label, case, the analytic sigma or None)
    ("旋转 30° 的方腔（折线，4 段）", "cavity_2d_n250_rot30_walls_smooth_lid_mesh", None),
    ("圆环 R₁/h = 5（折线，段长约 Δx）", "taylor_couette_2d_r5_layered_structured_cfl0p075_sdf_level3", "annulus"),
    ("圆环 R₁/h = 10", "taylor_couette_2d_r10_layered_structured_cfl0p075_sdf_level3", "annulus"),
    ("圆环 R₁/h = 20", "taylor_couette_2d_r20_layered_structured_cfl0p075_sdf_level3", "annulus"),
    ("正六边形（折线，6 段）", "hydrostatic_2d_hexagon_mesh", None),
    ("旋转 30° 的立方体 N = 50（12 个三角形）", "cavity3d_n50_rot30_walls_mesh", None),
    ("球 R = 0.5（网格，边 ≤ Δx）", "hydrostatic_3d_sphere_layered_poisson_per_layer_sdf_level3", "sphere"),
    ("圆柱加端板（网格，边约 Δx）", "taylor_couette_3d_mesh", None),
    ("圆环面 R = 1.6、r = 0.4（网格，边约 Δx）", "hydrostatic_3d_torus_mesh", "torus"),
)


def analytic_sigma(kind: str, points: np.ndarray) -> np.ndarray:
    if kind == "annulus":
        radius = np.linalg.norm(points[:, :2], axis=1)
        return np.minimum(1.0 - radius, radius - 0.5)
    if kind == "sphere":
        return 0.5 - np.linalg.norm(points, axis=1)
    if kind == "torus":
        from experiment.wall_crossing.general_geometry_cases import TORUS_MAJOR, TORUS_MINOR
        ring = np.linalg.norm(points[:, :2], axis=1) - TORUS_MAJOR
        return TORUS_MINOR - np.sqrt(ring * ring + points[:, 2] ** 2)
    raise ValueError(kind)


def texture_test(arguments) -> int:
    """G1: at random points within h of the wall, the texture's value (the device's linear filter, and an exact
    linear filter on the host) against the mesh's exact sigma; two groups by the distance to the nearest feature edge.
    Where the shape has an analytic sigma, the mesh's exact sigma against it as well (the mesh's own error)."""
    from experiment.v7.utils.wall_mesh_v7 import build_signed_distance_grid
    kernel = MeshKernel(arguments.device)
    rng = np.random.default_rng(SEED)
    lines = ["| 几何 | 纹理（texel = Δx） | 组 | 点数 | 纹理（设备的线性插值）− 精确 σ：最大 / 均方根（Δx） | 主机上精确权重的线性插值 − 精确 σ：最大 / 均方根 | "
             "设备 − 主机线性插值：最大 | 网格的精确 σ − 解析 σ：最大（Δx） | 线（最大 ≤ 0.01Δx） |",
             "|---|---|---|---|---|---|---|---|---|"]
    record = {}
    try:
        for label, case, analytic in TEXTURE_GEOMETRIES:
            if arguments.only and case not in arguments.only:
                continue
            geometry, support, spacing, dimension = case_geometry(case)
            surface = geometry.mesh.surface()
            lower, upper = surface.bounds()
            margin = support + 2.0 * spacing
            use_region = geometry.mesh.use
            mesh_only = dataclass_replace_mesh_use(geometry, "texture")
            grid = build_signed_distance_grid(mesh_only, lower - margin + 2.0 * spacing, upper + margin - 2.0 * spacing,
                                              spacing, support)
            # random points of the box within h of the wall
            wanted, points = arguments.points, np.zeros((0, 3))
            while points.shape[0] < wanted:
                trial = lower - support + rng.random((4 * wanted, 3)) * (upper - lower + 2.0 * support)
                if dimension == 2:
                    trial[:, 2] = 0.0
                near = np.abs(surface.signed_distance(trial)) < support
                points = np.concatenate([points, trial[near]])[:wanted]
            exact = surface.signed_distance(points)
            device_value = kernel.sample(grid, points, dimension)
            host_value = grid.sample(points)
            feature = surface.feature_distance(points, geometry.mesh.feature_angle_degrees)
            mesh_error = (float(np.abs(exact - analytic_sigma(analytic, points)).max() / spacing)
                          if analytic else None)
            entry = {"texels": [int(count) for count in grid.counts], "bytes": grid.bytes, "mesh_error": mesh_error,
                     "use": use_region, "groups": {}}
            # the third group (outside the task's two): sigma has a kink on the surface at equal distance from the two
            # faces of an edge, which reaches h / sin(half the fluid angle) from the edge (1.41 h at 90 degrees, 1.48 h
            # at the smallest supported 85), one texel more in the interpolation: beyond 2 h none of it is left
            for name, mask in (("离特征棱超过 h", feature > support), ("离特征棱不到 h", feature <= support),
                               ("其中：离特征棱超过 2 h（任务书之外加的一组）", feature > 2.0 * support)):
                if not mask.any():
                    lines.append(f"| {label} | {grid.counts[0]} × {grid.counts[1]} × {grid.counts[2]} | {name} | 0 | — | — | — | "
                                 f"{'—' if mesh_error is None else f'{mesh_error:.2e}'} | — |")
                    continue
                device_error = (device_value[mask] - exact[mask]) / spacing
                host_error = (host_value[mask] - exact[mask]) / spacing
                difference = (device_value[mask] - host_value[mask]) / spacing
                group = {"points": int(mask.sum()), "device_max": float(np.abs(device_error).max()),
                         "device_rms": float(np.sqrt((device_error ** 2).mean())),
                         "host_max": float(np.abs(host_error).max()),
                         "host_rms": float(np.sqrt((host_error ** 2).mean())),
                         "filter_max": float(np.abs(difference).max())}
                entry["groups"][name] = group
                verdict = "—（只报告）"
                if name == "离特征棱超过 h":
                    verdict = "过" if group["device_max"] <= 0.01 else "**没过**"
                lines.append(f"| {label} | {grid.counts[0]} × {grid.counts[1]} × {grid.counts[2]} | {name} | "
                             f"{group['points']:,} | {group['device_max']:.4f} / {group['device_rms']:.4f} | "
                             f"{group['host_max']:.4f} / {group['host_rms']:.4f} | {group['filter_max']:.4f} | "
                             f"{'—' if mesh_error is None else f'{mesh_error:.2e}'} | {verdict} |")
            record[case] = entry
    finally:
        kernel.close()
    write_table("texture.md", lines + [
        "", f"每个几何 {arguments.points:,} 个随机点（|σ| < h），纹理的格点值是精确 σ（float32），texel = Δx，覆盖网格的包围盒外扩 h + 2Δx。"
            "“设备”= 求解器的着色器函数在 RTX 5090 上用硬件线性插值取的值（`_test_wall_mesh.comp`）；“主机”= 同一张纹理用 float64 权重的线性插值。"
            "两者的差来自硬件插值权重的位数。精确 σ = 到三角形 / 线段的精确带符号距离。最后一列前的“网格 − 解析”是网格（折线）本身对解析形状的误差。"
            "线只判“离特征棱超过 h”这一组；“超过 2 h”一组是任务书之外加的：σ 在到一条棱的两个面等距的面上有折（从棱沿角平分面伸到 h / sin(流体角 / 2)，"
            "90° 时 1.41 h），折落在“超过 h”这一组里。"])
    save("texture.json", record)
    return 0


def dataclass_replace_mesh_use(geometry, use: str):
    import dataclasses
    return dataclasses.replace(geometry, mesh=dataclasses.replace(geometry.mesh, use=use))


# ------------------------------------------------------------------------------------------------ G2 the pairs
PAIR_CASES = (   # (label, the analytic case with the mesh's texture)
    ("旋转 30° 的方腔 250²", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_level3"),
    ("圆环 R₁/h = 5", "taylor_couette_2d_r5_layered_structured_cfl0p075_sdf_level3"),
    ("圆环 R₁/h = 10", "taylor_couette_2d_r10_layered_structured_cfl0p075_sdf_level3"),
    ("圆环 R₁/h = 20", "taylor_couette_2d_r20_layered_structured_cfl0p075_sdf_level3"),
    ("球 R = 0.5（R/h = 6.25）", "hydrostatic_3d_sphere_layered_poisson_per_layer_sdf_level3"),
    ("旋转 30° 的立方体 N = 50（任务书外加的）", "cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_level3"),
)
FLAG_RADII = (0.0, 3.0, 5.0, 10.0, 20.0, 40.0)


def exact_crossing(geometry, fluid: np.ndarray, walls: np.ndarray, iterations: int = 60) -> np.ndarray:
    """s in [0, 1]: where the segment fluid -> wall leaves Omega (bisection on min_k sigma_k of the analytic
    primitives, exact; a fluid particle is inside, a wall outside)."""
    from experiment.v7.utils.wall_geometry_v7 import minimum_primitive_distance
    low = np.zeros(fluid.shape[0])
    high = np.ones(fluid.shape[0])
    segment = walls - fluid
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        inside = minimum_primitive_distance(geometry, fluid + middle[:, None] * segment) > 0.0
        low = np.where(inside, middle, low)
        high = np.where(inside, high, middle)
    return 0.5 * (low + high)


def pair_test(arguments) -> int:
    """G2: every near-wall pair of a real case (3-D: the pairs of a random part of the near-wall fluid): s0 (level 2)
    and s1 (level 3) from the solver's shader function on the device against the exact crossing of the analytic
    geometry, as a length |s - s_exact| |r_j - r_i| / dx; by the wall's flag; and the flagged share against R_flag."""
    import dataclasses
    from scipy.spatial import cKDTree
    from experiment.v7.utils.wall_mesh_v7 import build_signed_distance_grid
    kernel = MeshKernel(arguments.device)
    rng = np.random.default_rng(SEED)
    lines = ["| 算例 | 组 | 对数 | s₀（二级）的误差 / Δx：中位数 / 95 % / 99 % / 最大 | s₁（三级）的误差 / Δx：中位数 / 95 % / 99 % / 最大 | "
             "默认（带标记的对走三级）：99 % / 最大 |", "|---|---|---|---|---|---|"]
    # the second table: the coefficient 1 + d / max(phi, floor) the pair's ghost values are built with (the shader's
    # depth ratio) against 1 / s_exact (capped as the floor caps it), relative; and the same with a texel of dx / 2
    modes = (("二级", "s0"), ("默认", "default"), ("全部对走三级", "s1"), ("全部对走三级，texel = Δx/2", "half"))
    coefficient_lines = ["| 算例 | 组 | 对数（占比） | " + " | ".join(
        f"{label}：系数的相对误差 中位数 / 95 % / 99 %；误差 > 10 % 的对占全部对的比例" for label, _ in modes) + " |",
        "|---|---|---|" + "---|" * len(modes)]
    share_lines = ["| 算例 | 量 | 个数 | " + " | ".join(
        f"R_flag = {radius:g} h" if radius else "只按特征棱" for radius in FLAG_RADII) + " |",
        "|---|---|---|" + "---|" * len(FLAG_RADII)]
    record = {}

    def quantiles(values: np.ndarray) -> str:
        if values.size == 0:
            return "—"
        return " / ".join(f"{value:.4f}" for value in (np.median(values), np.percentile(values, 95),
                                                       np.percentile(values, 99), values.max()))

    try:
        for label, name in PAIR_CASES:
            if arguments.only and name not in arguments.only:
                continue
            case = load_case(name)
            source = case.wall_source
            geometry = case.numerics.wall_crossing.geometry
            dimension = int(case.physics.dimension)
            support = float(source.smoothing_length)
            spacing = float(source.sdf.layer_spacing)
            floor = float(case.numerics.wall_crossing.distance_floor(spacing / 2.0))
            fluid = np.asarray(case.initial.positions, dtype=np.float64)
            walls = source.positions.astype(np.float64)
            tree = cKDTree(walls)
            near = np.flatnonzero(tree.query(fluid, k=1)[0] < support)
            if near.size > arguments.fluid:
                near = np.sort(rng.choice(near, arguments.fluid, replace=False))
            neighbours = tree.query_ball_point(fluid[near], support * (1.0 - 1e-9))
            counts = np.array([len(items) for items in neighbours])
            first = np.repeat(near, counts)
            second = np.concatenate([np.asarray(items, dtype=np.int64) for items in neighbours])
            identity = source.plane_ids[second].astype(np.uint32)
            pairs = np.zeros((first.size, 2, 4), dtype=np.float32)
            pairs[:, 0, :3] = fluid[first]
            pairs[:, 0, 3] = identity.view(np.float32)
            pairs[:, 1, :3] = walls[second]
            exact = exact_crossing(geometry, pairs[:, 0, :3].astype(np.float64), pairs[:, 1, :3].astype(np.float64))
            length = np.linalg.norm(pairs[:, 1, :3].astype(np.float64) - pairs[:, 0, :3].astype(np.float64), axis=1)
            errors, coefficient_errors = {}, {}
            cap = 1.0 + support / floor
            exact_coefficient = np.minimum(1.0 / np.maximum(exact, 1.0e-12), cap)
            everything = np.concatenate([walls, fluid])
            half_geometry = dataclasses.replace(geometry, mesh=dataclasses.replace(geometry.mesh, texture_spacing=0.5))
            half_grid = build_signed_distance_grid(half_geometry, everything.min(axis=0), everything.max(axis=0), spacing,
                                                   support)
            for key, refine, grid in (("s0", 0, source.sdf), ("s1", 2, source.sdf), ("default", 1, source.sdf),
                                      ("half", 2, half_grid)):
                result = kernel.run(grid, pairs, dimension, floor, refine)
                crossing = result[:, 1, 1].astype(np.float64)
                errors[key] = np.abs(crossing - exact) * length / spacing
                coefficient_errors[key] = np.abs(1.0 + result[:, 0, 3].astype(np.float64) - exact_coefficient) / exact_coefficient
            flagged = (identity & 16) != 0
            surface = geometry.mesh.surface()
            fluid_feature = surface.feature_distance(fluid[first], geometry.mesh.feature_angle_degrees) < support
            groups = (("带标记的壁面粒子", flagged), ("不带标记", ~flagged),
                      ("其中：不带标记，流体粒子离特征棱不到 h", ~flagged & fluid_feature),
                      ("其中：不带标记，流体粒子离特征棱超过 h", ~flagged & ~fluid_feature))
            entry = {"pairs": int(first.size), "fluid": int(near.size), "groups": {}}
            for group, mask in groups:
                entry["groups"][group] = {key: {"median": float(np.median(value[mask])) if mask.any() else None,
                                                "p99": float(np.percentile(value[mask], 99)) if mask.any() else None,
                                                "max": float(value[mask].max()) if mask.any() else None}
                                          for key, value in errors.items()}
                entry["groups"][group]["pairs"] = int(mask.sum())
                default = errors["default"][mask]
                lines.append(f"| {label} | {group} | {int(mask.sum()):,}（{100.0 * mask.mean():.1f} %） | "
                             f"{quantiles(errors['s0'][mask])} | {quantiles(errors['s1'][mask])} | "
                             + (f"{np.percentile(default, 99):.4f} / {default.max():.4f}" if mask.any() else "—") + " |")
                if mask.any():
                    cells = []
                    entry["groups"][group]["coefficient"] = {}
                    for _, key in modes:
                        value = coefficient_errors[key][mask]
                        share = float((coefficient_errors[key][mask] > 0.1).sum() / mask.size)
                        entry["groups"][group]["coefficient"][key] = {
                            "median": float(np.median(value)), "p95": float(np.percentile(value, 95)),
                            "p99": float(np.percentile(value, 99)), "share_above_10_percent": share}
                        cells.append(f"{100 * np.median(value):.2f} % / {100 * np.percentile(value, 95):.1f} % / "
                                     f"{100 * np.percentile(value, 99):.1f} %；{100 * share:.2f} %")
                    coefficient_lines.append(f"| {label} | {group} | {int(mask.sum()):,}（{100.0 * mask.mean():.1f} %） | "
                                             + " | ".join(cells) + " |")
            # the flagged share of the walls against R_flag
            feature = surface.feature_distance(walls, geometry.mesh.feature_angle_degrees) < support
            radius = source.sdf.curvature_radius(np.asarray(source.nearest_points, dtype=np.float64))
            shares = [float((feature | (radius < value * support)).mean()) for value in FLAG_RADII]
            pair_shares = [float((feature | (radius < value * support))[second].mean()) for value in FLAG_RADII]
            entry["flag_share"] = dict(zip([str(value) for value in FLAG_RADII], shares))
            entry["flag_pair_share"] = dict(zip([str(value) for value in FLAG_RADII], pair_shares))
            entry["feature_share"] = float(feature.mean())
            share_lines.append(f"| {label} | 带标记的对占全部近壁对 | {first.size:,} 对 | "
                               + " | ".join(f"{100.0 * share:.1f} %" for share in pair_shares) + " |")
            share_lines.append(f"| {label} | 带标记的壁面粒子占全部壁面粒子 | {walls.shape[0]:,} 个 | "
                               + " | ".join(f"{100.0 * share:.1f} %" for share in shares) + " |")
            record[name] = entry
    finally:
        kernel.close()
    write_table("pairs.md", lines + [
        "", "真实算例的初始粒子里所有距离 < h 的流体–壁面对（3-D 取近壁流体的一个随机子集）。s 是交点在连线 i → j 上的位置，"
            "s₀ = 只用第 2 步，s₁ = 所有对都再做第 3 步（诊断开关），“默认” = 只有带标记的壁面粒子的对做第 3 步；都由求解器的着色器函数在设备上算"
            "（`_test_wall_mesh.comp`，同一张纹理）。精确的 s = 连线离开解析区域 Ω 的位置（对 min_k σ_k 二分）。误差 = |s − s 精确| · |r_j − r_i| / Δx。"
            "圆和球的纹理来自折线 / 网格，所以误差里含折线本身对圆的偏差。"]
        + [""] + share_lines + ["", "带标记的对（它的壁面粒子带标记）和带标记的壁面粒子所占的比例随 R_flag 的变化（标记 = 离特征棱不到 h，或最近壁面点处的曲率半径 < R_flag；"
                                "默认 R_flag = 5 h；曲率半径由纹理的二阶差分得到，所以 R 正好等于 R_flag 的圆上只有一部分粒子带标记）。"])
    write_table("pairs_coefficient.md", coefficient_lines + [
        "", "同一批对。系数 = 1 + d / max(φ, 0.25Δx)，就是着色器用来外推壁面粒子的速度、压力的那个数（测试着色器返回的 depth ratio 加 1）；"
            "精确值取 1 / s 精确（上限 1 + h / 下限，与下限的作用相同）。相对误差 = |系数 − 精确| / 精确。每格最后一个数是这一组里误差超过 10 % 的对"
            "占**全部**对的比例，所以各组可以相加。最后一栏的纹理 texel = Δx/2（标记不变）。"])
    save("pairs.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ B1 generation
GENERATION_PAIRS = (   # (label, the mesh case, the analytic case with wall_layout layered)
    ("旋转 30° 的方腔 250²（折线 4 段）", "cavity_2d_n250_rot30_walls_smooth_lid_mesh",
     "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured"),
    ("圆环 R₁/h = 10（折线，段长约 Δx）", "taylor_couette_2d_r10_mesh", "taylor_couette_2d_r10_layered_structured_cfl0p075"),
    ("正六边形（折线 6 段；任务书外加的）", "hydrostatic_2d_hexagon_mesh", "hydrostatic_2d_hexagon_default_rule7"),
    ("旋转 30° 的立方体 N = 50（12 个三角形）", "cavity3d_n50_rot30_walls_mesh",
     "cavity3d_n50_rot30_walls_layered_poisson_per_layer"),
    ("圆柱加端板（15,072 个三角形）", "taylor_couette_3d_mesh", "taylor_couette_3d_layered_poisson_per_layer"),
)


def generation_one(name: str) -> dict:
    """One full load (no time step): counts, |Omega| as the loader prints it, the nearest neighbours, the largest gap
    of the wall band (random points with -L dx < sigma < 0, the distance to the nearest wall) and the walls per
    layer; sigma is the case's own exact region distance (the mesh's, or the primitives')."""
    import re
    import time
    from scipy.spatial import cKDTree
    from experiment.v7.utils.case_loader_v7 import load_case_v7
    from experiment.v7.utils.wall_geometry_v7 import signed_distance
    buffer = io.StringIO()
    started = time.perf_counter()
    with contextlib.redirect_stdout(buffer):
        case = load_case_v7(CASES / name / "case.yaml")
    seconds = time.perf_counter() - started
    text = buffer.getvalue()
    geometry = case.numerics.wall_crossing.geometry
    _, support, spacing, dimension = case_geometry(name)
    walls = case.wall_source.positions[:, :3].astype(np.float64)
    fluid = np.asarray(case.initial.positions, dtype=np.float64)[:, :3]
    lower, upper = walls.min(axis=0), walls.max(axis=0)
    scale = float(np.linalg.norm((upper - lower)[:dimension]))
    reach = support + 2.0 * spacing

    def sigma(points: np.ndarray) -> np.ndarray:
        return np.concatenate([signed_distance(geometry, block, reach, scale)
                               for block in np.array_split(points, max(1, points.shape[0] // 200_000))])
    depth = -sigma(walls)
    layer = np.floor(depth / spacing).astype(np.int64)
    layer_count = int(layer.max()) + 1
    wall_tree = cKDTree(walls[:, :dimension])
    wall_nearest = wall_tree.query(walls[:, :dimension], k=2)[0][:, 1]
    fluid_nearest = cKDTree(fluid[:, :dimension]).query(fluid[:, :dimension], k=2)[0][:, 1]
    fluid_wall = wall_tree.query(fluid[:, :dimension])[0]
    rng = np.random.default_rng(SEED)
    band = np.zeros((0, 3))
    wanted = 1_500_000 if dimension == 2 else 3_000_000
    while band.shape[0] < wanted:
        trial = lower + rng.random((wanted, 3)) * (upper - lower)
        if dimension == 2:
            trial[:, 2] = 0.0
        value = sigma(trial)
        band = np.concatenate([band, trial[(value < 0.0) & (value > -layer_count * spacing)]])[:wanted]
    gap = wall_tree.query(band[:, :dimension])[0]
    volume = re.search(r"against the region's ([0-9.eE+-]+) \(([^)]*)\)", text)
    out = {"case": name, "dimension": dimension, "walls": int(walls.shape[0]), "fluid": int(fluid.shape[0]),
           "layers": [int((layer == index).sum()) for index in range(layer_count)],
           "depth_error": float(np.abs(depth - (layer + 0.5) * spacing).max() / spacing),
           "volume": float(volume.group(1)) if volume else None, "volume_method": volume.group(2) if volume else "",
           "fluid_volume": float(fluid.shape[0] * spacing ** dimension),
           "wall_nearest_minimum": float(wall_nearest.min() / spacing),
           "wall_nearest_mean": float(wall_nearest.mean() / spacing),
           "fluid_nearest_minimum": float(fluid_nearest.min() / spacing),
           "fluid_wall_minimum": float(fluid_wall.min() / spacing), "gap_maximum": float(gap.max() / spacing),
           "gap_samples": int(band.shape[0]), "load_seconds": seconds}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / f"generation_walls_{name}.npz", walls=walls, layer=layer)
    save(f"generation_{name}.json", out)
    return out


def generation(arguments) -> int:
    """B1: the mesh (polyline) against the analytic primitives with wall_layout layered, the same shape."""
    from experiment.wall_crossing.geometry_p2_round4 import matched
    lines = ["| 几何 | 来源 | 壁面粒子（各层） | 流体粒子 | \\|Ω\\|（方法） | N Δx^D − \\|Ω\\| | 壁面最近邻：最小 / 平均（Δx） | 流体最近邻最小 / 流–壁最小（Δx） | "
             "壁面带里的最大空隙（Δx） | 壁面离自己那层（Δx） | 网格对解析：壁面位置的最大差（Δx） | 加载（s） |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    record = {}
    for label, mesh_case, analytic_case in GENERATION_PAIRS:
        if arguments.only and mesh_case not in arguments.only:
            continue
        results = {}
        for source, name in (("解析", analytic_case), ("网格", mesh_case)):
            cached = CACHE / f"generation_{name}.json"
            results[source] = (json.loads(cached.read_text(encoding="utf-8"))
                               if cached.exists() and not arguments.force else generation_one(name))
        first = np.load(CACHE / f"generation_walls_{analytic_case}.npz")["walls"]
        second = np.load(CACHE / f"generation_walls_{mesh_case}.npz")["walls"]
        spacing = (results["解析"]["fluid_volume"] / results["解析"]["fluid"]) ** (1.0 / results["解析"]["dimension"])
        difference = matched(first, second) / spacing
        record[mesh_case] = {"results": results, "difference": difference}
        for source in ("解析", "网格"):
            row = results[source]
            lines.append(
                f"| {label} | {source} | {row['walls']:,}（{'、'.join(f'{count:,}' for count in row['layers'])}） | "
                f"{row['fluid']:,} | {row['volume']:.8g}（{row['volume_method']}） | "
                f"{100.0 * (row['fluid_volume'] / row['volume'] - 1.0):+.4f} % | "
                f"{row['wall_nearest_minimum']:.3f} / {row['wall_nearest_mean']:.3f} | "
                f"{row['fluid_nearest_minimum']:.3f} / {row['fluid_wall_minimum']:.3f} | {row['gap_maximum']:.3f} | "
                f"{row['depth_error']:.1e} | "
                + ("—" if source == "解析" else ("个数不同，不比" if not np.isfinite(difference) else f"{difference:.2e}"))
                + f" | {row['load_seconds']:.0f} |")
            print(lines[-1], flush=True)
    write_table("generation.md", lines + [
        "", "各算例完整加载一次（不跑时间步）。层 = floor(深度 / Δx)，深度 = −σ，σ 用各自的精确带符号距离（网格：到三角形 / 线段；解析：图元）。"
            "最大空隙：壁面带（−LΔx < σ < 0，L = 层数）里 150 万（2-D）/ 300 万（3-D）个随机点到最近壁面粒子的距离的最大值。"
            "“壁面位置的最大差”= 两组壁面粒子互相找最近点的最大距离（个数相同时）；3-D 的 `poisson` 撒点两边各自随机，位置不逐点对应，只比统计量。"])
    save("generation.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ registers
REGISTER_CASES = (   # (label, case)
    ("2-D 方腔 250² 转 30°：解析", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured"),
    ("2-D 方腔 250² 转 30°：二级", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_level2"),
    ("2-D 方腔 250² 转 30°：三级", "cavity_2d_n250_rot30_walls_smooth_lid_layered_structured_sdf_level3"),
    ("2-D Taylor–Couette R₁/h = 10（转动物体）：解析", "taylor_couette_2d_r10_layered_structured_cfl0p075"),
    ("2-D Taylor–Couette R₁/h = 10：三级", "taylor_couette_2d_r10_layered_structured_cfl0p075_sdf_level3"),
    ("3-D 立方体 N = 100 转 30°：解析", "cavity3d_n100_rot30_walls_layered_poisson"),
    ("3-D 立方体 N = 100 转 30°：二级", "cavity3d_n100_rot30_walls_layered_poisson_sdf_level2"),
    ("3-D 立方体 N = 100 转 30°：三级", "cavity3d_n100_rot30_walls_layered_poisson_sdf_level3"),
    ("3-D 立方体 N = 100 转 30°：全部对走三级（诊断）", "cavity3d_n100_rot30_walls_layered_poisson_sdf_all"),
    ("3-D 圆柱加端板（转动物体）：解析", "taylor_couette_3d_layered_poisson_per_layer"),
    ("3-D 圆柱加端板：二级", "taylor_couette_3d_layered_poisson_per_layer_sdf_level2"),
    ("3-D 圆柱加端板：三级", "taylor_couette_3d_layered_poisson_per_layer_sdf_level3"),
    ("3-D 圆柱加端板：全部对走三级（诊断）", "taylor_couette_3d_layered_poisson_per_layer_sdf_all"),
)


def registers(arguments) -> int:
    """The register count of the near-wall pipelines (VK_KHR_pipeline_executable_properties through
    pipeline_statistics.py; nothing dispatched), the mesh builds next to the analytic ones."""
    from experiment.wall_crossing.wall_store_check import theoretical_occupancy
    out = ROUND / "registers"
    out.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8",
                   "V7_WALL_CROSSING_SPLIT_DISPATCH": "1", "V7_FLUID_RELAX_DEVICE": str(arguments.device)}
    wanted = (("correction_density_all_split_near_wall", "融合遍 近壁"), ("force_all_split_near_wall", "受力 近壁"),
              ("correction_density_all_split_interior", "融合遍 内部"), ("force_all_split_interior", "受力 内部"))
    lines = ["| 算例 | " + " | ".join(f"{label}：寄存器 / 理论占用率" for _, label in wanted) + " |",
             "|---|" + "---|" * len(wanted)]
    summary = {}
    for label, case in REGISTER_CASES:
        path = out / f"{case}.json"
        if not path.exists() or arguments.force:
            result = subprocess.run([sys.executable, str(REPOSITORY_ROOT / "experiment" / "wall_crossing" /
                                                         "pipeline_statistics.py"), "--case",
                                     f"cases/general_geometry/{case}/case.yaml", "--device", str(arguments.device),
                                     "--filter", "correction_density,force", "--out", str(path)],
                                    env=environment, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    cwd=str(REPOSITORY_ROOT))
            if result.returncode != 0:
                raise RuntimeError(result.stdout[-2000:] + result.stderr[-2000:])
        report = json.loads(path.read_text(encoding="utf-8"))
        cells = []
        summary[case] = {}
        for pipeline, _ in wanted:
            entry = report["pipelines"].get(pipeline)
            if not entry:
                cells.append("—")
                continue
            count = int(entry[0]["statistics"]["Register Count"])
            summary[case][pipeline] = count
            cells.append(f"{count} / {100 * theoretical_occupancy(count):.1f} %")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
        print(lines[-1], flush=True)
    write_table("registers.md", lines + [
        "", "`pipeline_statistics.py`（VK_KHR_pipeline_executable_properties，不派发），`V7_WALL_CROSSING_SPLIT_DISPATCH=1` 下的近壁 / 内部管线；"
            "占用率按 `wall_store_check.theoretical_occupancy`（GB202：寄存器按 8 取整，工作组 4 个 warp，每个 SM 48 个 warp）。"
            "“全部对走三级”与“带标记的走三级”是同一个模块、不同的 spec 常量 154，驱动按常量各编一份。"])
    save("registers.json", summary)
    return 0


# ------------------------------------------------------------------------------------------------ A and B: the runs
MODES = (("analytic", "解析"), ("level2", "二级"), ("level3", "三级（默认：带标记的壁面粒子再取一次）"),
         ("all", "全部对走三级（诊断开关；任务书外加跑）"))
A2_LOCAL = ROUND / "couette_a2"
A2_REMOTE = ROUND / "remote" / "couette_a2"
A2_RUNS = {5: 2, 10: 3, 20: 2}


def couette_runs(ratio: int, mode: str) -> list:
    from experiment.wall_crossing import thesis_check
    entries = []
    for run in range(1, A2_RUNS[ratio] + 1):
        for root in (A2_LOCAL, A2_REMOTE):
            entry = thesis_check.couette_entry(root, f"r{ratio}_{mode}_r{run}")
            if entry:
                entry["where"] = "远端" if root == A2_REMOTE else "本机"
                entries.append(entry)
                break
    return entries


def couette_table(arguments) -> int:
    """A2: Taylor-Couette R1/h = 5, 10, 20, CFL 0.075, the same particles (wall_layout layered, structured), the pair
    geometry analytic / level 2 / level 3 (+ the added level 3 for every pair). The line (R1/h >= 10), level 3 against
    analytic: |torque difference| <= 0.01 pp, and v_theta indistinguishable (Welch p > 0.05) or <= 1.2 x."""
    from scipy import stats
    lines = ["| R₁/h | 交点 | 次数 | v_θ 的 L2 误差 ×10⁻⁴（各次） | 平均 ± 标准差 | 力矩误差 %（各次） | 平均 | 压力 L2 ×10⁻³（平均） | "
             "粒子数守恒 | 对解析：力矩差（pp） | v_θ 误差之比 | Welch p（v_θ） | 线 |", "|---|" + "---|" * 12]
    record, verdicts = {}, {}
    for ratio in (5, 10, 20):
        groups = {mode: couette_runs(ratio, mode) for mode, _ in MODES}
        reference = groups["analytic"]
        for mode, label in MODES:
            runs = groups[mode]
            if not runs:
                lines.append(f"| {ratio} | {label} | 0 | 没跑完 |" + " |" * 9)
                continue
            velocity = np.array([1.0e4 * run["velocity"] for run in runs])
            torque = np.array([100.0 * run["torque"] for run in runs])
            pressure = np.array([1.0e3 * run["pressure"] for run in runs])
            entry = {"runs": len(runs), "velocity": velocity.tolist(), "torque": torque.tolist(),
                     "alive": all(run["alive_constant"] for run in runs), "where": sorted({run["where"] for run in runs})}
            cells = ["—", "—", "—", "—"]
            if mode != "analytic" and reference:
                reference_velocity = np.array([1.0e4 * run["velocity"] for run in reference])
                reference_torque = np.array([100.0 * run["torque"] for run in reference])
                difference = float(torque.mean() - reference_torque.mean())
                ratio_value = float(velocity.mean() / reference_velocity.mean())
                p_value = (float(stats.ttest_ind(velocity, reference_velocity, equal_var=False).pvalue)
                           if len(velocity) > 1 and len(reference_velocity) > 1 else float("nan"))
                passed = abs(difference) <= 0.01 and (p_value > 0.05 or ratio_value <= 1.2)
                entry.update({"torque_difference": difference, "velocity_ratio": ratio_value, "welch_p": p_value,
                              "passed": passed})
                verdict = ("过" if passed else "**没过**") if ratio >= 10 else ("（不设线）" + ("过" if passed else "没过"))
                if mode == "level3" and ratio >= 10:
                    verdicts[ratio] = passed
                cells = [f"{difference:+.4f}", f"{ratio_value:.2f}", f"{p_value:.3f}", verdict]
            record[f"{ratio}_{mode}"] = entry
            lines.append(
                f"| {ratio} | {label} | {len(runs)}（{'、'.join(entry['where'])}） | "
                + "、".join(f"{value:.2f}" for value in velocity) + " | "
                + (f"{velocity.mean():.2f} ± {velocity.std(ddof=1):.2f}" if len(runs) > 1 else f"{velocity.mean():.2f}")
                + " | " + "、".join(f"{value:+.4f}" for value in torque) + f" | {torque.mean():+.4f} | "
                + f"{pressure.mean():.2f} | {'是' if entry['alive'] else '**否**'} | " + " | ".join(cells) + " |")
    write_table("couette.md", lines + [
        "", "2-D Taylor–Couette，R₂ = 2R₁，Re 100，CFL 0.075，到 t = 40，平均窗口 35–40；同一组粒子（解析图元生成，`layered` + `structured`），"
            "纹理来自两个圆的折线（段长约 Δx）。误差对粒子自己所在的半径算（`*_particles`）。线（R₁/h ≥ 10，三级对解析）："
            "力矩误差之差 ≤ 0.01 pp，且 v_θ 分不出（Welch p > 0.05）或不超过解析的 1.2 倍。R_flag = 5 h 时 R₁/h = 10、20 的圆没有带标记的壁面粒子，"
            "那里“三级”与“二级”算的是同一样东西（差别只是各次之间的涨落）；“全部对走三级”是任务书之外加跑的。"])
    save("couette.json", {"rows": record, "verdicts": verdicts})
    return 0


A1_RUNS = (("analytic", "解析", ROUND / "remote" / "cavity", "a1_analytic"),
           ("level2", "二级", ROUND / "remote" / "cavity", "a1_level2"),
           ("level3", "三级", ROUND / "remote" / "cavity", "a1_level3"),
           ("level3_texel_half", "三级，texel = Δx/2", ROUND / "a1" / "cavity", "a1_level3_texel_half"),
           ("all", "全部对走三级（任务书外加跑）", ROUND / "a1" / "cavity", "a1_all"))


def cavity_table(arguments) -> int:
    """A1: the turned 250^2 cavity (walls only, smooth lid), one run each; the four quantities over the windows
    80-100 and 90-110 (rounds 4-8's analysis); the line: level 3 against analytic within 0.05 % in all four."""
    from experiment.wall_crossing import geometry_p2_round1 as round1
    from experiment.wall_crossing import general_geometry_round4 as general4
    quantities, symbols = general4.QUANTITIES, general4.SYMBOLS

    def analyse(root, name, window):
        saved = round1.CACHE
        round1.CACHE = CACHE
        try:
            entry = round1.analyse(root, name, 250, window)
        finally:
            round1.CACHE = saved
        return None if entry is None or "missing" in entry else entry
    lines = ["| 交点 | 窗口 | " + " | ".join(symbols[key] for key in quantities) + " | 对解析的差 %："
             + "、".join(symbols[key] for key in quantities) + " | 最大 \\|差\\| % | 线（≤ 0.05 %） |",
             "|---|---|" + "---|" * (len(quantities) + 3)]
    record = {}
    values = {}
    for key, label, root, name in A1_RUNS:
        for window in ("80-100", "90-110"):
            entry = analyse(root, name, window)
            if entry is None:
                lines.append(f"| {label} | {window} | 没跑完 |" + " |" * (len(quantities) + 2))
                continue
            values[(key, window)] = {quantity: float(entry["values"][quantity]) for quantity in quantities}
    for key, label, root, name in A1_RUNS:
        largest_all = 0.0
        for window in ("80-100", "90-110"):
            mine, reference = values.get((key, window)), values.get(("analytic", window))
            if mine is None:
                continue
            cells = " | ".join(f"{mine[quantity]:+.6f}" for quantity in quantities)
            if key == "analytic" or reference is None:
                lines.append(f"| {label} | {window} | {cells} | — | — | — |")
                continue
            differences = {quantity: 100.0 * (abs(mine[quantity]) - abs(reference[quantity])) / abs(reference[quantity])
                           for quantity in quantities}
            largest = max(abs(value) for value in differences.values())
            largest_all = max(largest_all, largest)
            record[f"{key}_{window}"] = {"values": mine, "differences": differences, "largest": largest}
            lines.append(f"| {label} | {window} | {cells} | " + "、".join(f"{differences[quantity]:+.4f}" for quantity in quantities)
                         + f" | {largest:.4f} | " + ("过" if largest <= 0.05 else "**没过**") + " |")
        if key != "analytic" and any(f"{key}_{window}" in record for window in ("80-100", "90-110")):
            record[key] = {"largest": largest_all, "passed": largest_all <= 0.05}
    write_table("cavity.md", lines + [
        "", "旋转 30° 的方腔 250²，只转墙，光滑盖速，Re 1000；同一组粒子（`layered` + `structured` + `flush` + 松弛），`cavity_run.py` 到 t = 110，"
            "各 1 次。四个量和两个窗口同第四–八轮；差 = (|量| − |解析的量|) / |解析的量|。解析、二级、三级在远端的 5090 上跑（三个同时），"
            "texel = Δx/2 和“全部对走三级”在本机的 5090 上跑。"])
    save("cavity.json", record)
    return 0


def series_rows(directory: pathlib.Path):
    import csv
    path = directory / "series.csv"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def cube_table(arguments) -> int:
    """A3: the turned N = 50 cube cavity (walls only), box_run to t = 10, one run each; the kinetic energy at the end
    and its mean over t in [8, 10]; the line: level 3 against analytic within 0.2 %."""
    lines = ["| 交点 | 到 t | 动能（末） | 对解析 % | 动能（t = 8–10 的平均） | 对解析 % | 粒子数 | 最大速度 | 离墙最小距离 / Δx | 回退 / 溢出 | "
             "步 / 秒 | 线（末动能差 ≤ 0.2 %） |", "|---|" + "---|" * 11]
    record = {}
    reference = None
    for mode, label in MODES:
        directory = ROUND / "a3" / "box_run" / f"cube_{mode}"
        rows = series_rows(directory)
        if not rows or not (directory / "summary.json").exists():
            lines.append(f"| {label} | 没跑完 |" + " |" * 10)
            continue
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        time = np.array([float(row["time"]) for row in rows])
        energy = np.array([float(row["kinetic_energy"]) for row in rows])
        alive = sorted({int(row["alive"]) for row in rows})
        entry = {"time": float(time[-1]), "final": float(energy[-1]), "mean": float(energy[time >= 8.0].mean()),
                 "alive": alive, "speed": max(float(row["speed_maximum"]) for row in rows),
                 "wall": min(float(row["wall_distance_minimum_over_spacing"]) for row in rows),
                 "fallbacks": max(int(row["gradient_fallbacks"]) for row in rows),
                 "overflow": max(int(row["overflow"]) for row in rows), "rate": float(summary["steps_per_second"])}
        if mode == "analytic":
            reference = entry
        cells = ["—", "—", "—"]
        if reference is not None and mode != "analytic":
            entry["final_difference"] = 100.0 * (entry["final"] / reference["final"] - 1.0)
            entry["mean_difference"] = 100.0 * (entry["mean"] / reference["mean"] - 1.0)
            entry["passed"] = abs(entry["final_difference"]) <= 0.2
            cells = [f"{entry['final_difference']:+.3f}", f"{entry['mean_difference']:+.3f}",
                     "过" if entry["passed"] else "**没过**"]
        record[mode] = entry
        lines.append(f"| {label} | {entry['time']:.2f} | {entry['final']:.4f} | {cells[0]} | {entry['mean']:.4f} | {cells[1]} | "
                     f"{'、'.join(f'{count:,}' for count in alive)} | {entry['speed']:.3f} | {entry['wall']:.3f} | "
                     f"{entry['fallbacks']} / {entry['overflow']} | {entry['rate']:.0f} | {cells[2]} |")
    write_table("cube.md", lines + [
        "", "3-D 立方体方腔 N = 50，只转墙 30°，均匀盖速；同一组粒子（`layered` + `poisson` + 按层松弛 + `flush` + 松弛），纹理来自同一个立方体的"
            " 12 个三角形；`box_run.py` 到 t = 10，各 1 次，本机的无显示 5090。"])
    save("cube.json", record)
    return 0


HEXAGON_REFERENCE = [REPOSITORY_ROOT / "logs" / "geometry_p2" / "round4" / "hydrostatic" / f"hexagon_structured_r{run}"
                     for run in (1, 2, 3)]
COUETTE_3D_REFERENCE = [REPOSITORY_ROOT / "logs" / "geometry_p2" / "round4" / "smoke" / "box_run" / f"couette3d_per_layer_r{run}"
                        for run in (1, 2)]


def rest_table(arguments) -> int:
    """B2: the hexagon from a polyline (hydrostatic, 2 runs; the line: rms and max <= 1.2 x rule 7's), the 3-D
    Taylor-Couette from a mesh (2 runs, no particle lost), the torus (hydrostatic to t = 10, 2 runs, no loss)."""
    from experiment.wall_crossing import general_geometry_round7 as round7
    from experiment.wall_crossing import geometry_p2_round1 as round1
    lines = ["| 算例 | 来源 | 次数 | 到 t | \\|v\\| 最大 / √(gH)（各次） | 中位数 | \\|v\\| rms（各次） | 中位数 | 压力误差 rms / ρgH | 粒子数（末 / 初） | "
             "离墙最小距离 / Δx | 线 |", "|---|" + "---|" * 11]
    record = {}

    def hydrostatic_runs(paths):
        out = []
        for path in paths:
            summary_path = path / "summary.json"
            entry = round7.hydrostatic_summary(summary_path)
            if entry is None:
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            entry["alive"] = summary.get("alive_at_last_sample")
            entry["particles"] = summary.get("particles")
            out.append(entry)
        return out

    def row(label, source, runs):
        done = [run for run in runs if not run["failed"]]
        if not done:
            return f"| {label} | {source} | {len(runs)} | 没跑完 / 失败 |" + " |" * 7, None
        maximum = float(np.median([run["max"] for run in done]))
        rms = float(np.median([run["rms"] for run in done]))
        alive = "、".join("?" if run.get("alive") is None else f"{run['alive']:,} / {run['particles']:,}" for run in done)
        text = (f"| {label} | {source} | {len(done)}" + (f"（另有 {len(runs) - len(done)} 次失败）" if len(done) < len(runs) else "")
                + f" | {min(run['time'] for run in done):.2f} | " + "、".join(f"{run['max']:.2e}" for run in done)
                + f" | {maximum:.2e} | " + "、".join(f"{run['rms']:.2e}" for run in done) + f" | {rms:.2e} | "
                + "、".join(f"{100 * run['pressure']:.3f} %" for run in done) + f" | {alive} | "
                + f"{min(run['wall_distance'] for run in done):.3f} | ")
        return text, {"max": maximum, "rms": rms, "runs": done}
    reference_text, reference = row("正六边形，静水", "解析图元，规则 7（第四轮的 `structured`，3 次）", hydrostatic_runs(HEXAGON_REFERENCE))
    lines.append(reference_text + "— |")
    mesh_text, mesh = row("正六边形，静水", "折线（6 段）", hydrostatic_runs([ROUND / "b2" / "hydrostatic" / f"hexagon_mesh_r{run}" for run in (1, 2)]))
    if mesh and reference:
        ratios = (mesh["max"] / reference["max"], mesh["rms"] / reference["rms"])
        passed = max(ratios) <= 1.2
        record["hexagon"] = {"max_ratio": ratios[0], "rms_ratio": ratios[1], "passed": passed, "mesh": mesh, "reference": reference}
        lines.append(mesh_text + f"最大 {ratios[0]:.2f} 倍、rms {ratios[1]:.2f} 倍规则 7（线 ≤ 1.2 倍）：" + ("过" if passed else "**没过**") + " |")
    else:
        lines.append(mesh_text + "没判 |")
    torus_text, torus = row("圆环面 R = 1.6、r = 0.4，静水", "网格（158,508 个三角形）",
                            hydrostatic_runs([ROUND / "b2" / "hydrostatic" / f"torus_mesh_r{run}" for run in (1, 2)]))
    if torus:
        kept = all(run.get("alive") == run.get("particles") for run in torus["runs"])
        record["torus"] = {"kept": kept, **{key: torus[key] for key in ("max", "rms")}, "runs": torus["runs"]}
        lines.append(torus_text + "粒子不丢：" + ("过" if kept and len(torus["runs"]) == 2 else "**没过**") + " |")
    else:
        lines.append(torus_text + "没判 |")
    write_table("rest.md", lines + ["", "`hydrostatic.py` 到 t = 10；|v| 取最后五分之一时间段，√(gH) 用区域在重力方向的高度。"])
    couette_lines = ["| 来源 | 次 | 到 t | 粒子数（全程出现过的值） | 动能（末） | 最大速度 | 离墙最小距离 / Δx | 回退 / 溢出 | 线（粒子不丢） |",
                     "|---|" + "---|" * 8]
    for source, paths in (("解析图元（第四轮，`layered` + `poisson` + 按层松弛）", COUETTE_3D_REFERENCE),
                          ("网格（15,072 个三角形）", [ROUND / "b2" / "box_run" / f"couette3d_mesh_r{run}" for run in (1, 2)])):
        for index, path in enumerate(paths, 1):
            entry = round1.smoke_entry(path)
            if entry is None:
                couette_lines.append(f"| {source} | {index} | 没跑完 |" + " |" * 6)
                continue
            record[f"couette3d_{'mesh' if '网格' in source else 'analytic'}_{index}"] = entry
            couette_lines.append(f"| {source} | {index} | {entry['time']:.2f} | {'、'.join(f'{count:,}' for count in entry['alive'])} | "
                                 f"{entry['ke']:.4f} | {entry['speed']:.3f} | {entry['wall']:.3f} | {entry['fallbacks']} / {entry['overflow']} | "
                                 + ("—" if "解析" in source else ("过" if entry["kept"] else "**没过**")) + " |")
    write_table("couette3d.md", couette_lines + ["", "3-D 圆柱加端板（内筒转动），`box_run.py` 到 t = 10。"])
    save("rest.json", record)
    return 0


def flagged_pair_share(name: str, limit: int = 20_000) -> dict:
    """The share of the fluid-wall pairs within h whose wall is flagged, in the case's initial particles (the pairs of
    a random part of the near-wall fluid)."""
    from scipy.spatial import cKDTree
    case = load_case(name)
    source = case.wall_source
    support = float(source.smoothing_length)
    fluid = np.asarray(case.initial.positions, dtype=np.float64)[:, :3]
    walls = source.positions[:, :3].astype(np.float64)
    tree = cKDTree(walls)
    near = np.flatnonzero(tree.query(fluid, k=1)[0] < support)
    rng = np.random.default_rng(SEED)
    chosen = near if near.size <= limit else np.sort(rng.choice(near, limit, replace=False))
    second = np.concatenate([np.asarray(items, dtype=np.int64)
                             for items in tree.query_ball_point(fluid[chosen], support * (1.0 - 1e-9))])
    flagged = (source.plane_ids[second].astype(np.uint32) & 16) != 0
    return {"fluid": int(fluid.shape[0]), "walls": int(walls.shape[0]), "near_wall_fluid": int(near.size),
            "pair_share": float(flagged.mean()), "wall_share": float(((source.plane_ids.astype(np.uint32) & 16) != 0).mean()),
            "texels": [int(count) for count in source.sdf.counts], "bytes": int(source.sdf.bytes)}


COST_SETS = (("cube", "3-D 立方体 N = 100（转 30°）", "cavity3d_n100_rot30_walls_layered_poisson"),
             ("couette", "3-D 圆柱加端板", "taylor_couette_3d_layered_poisson_per_layer"))
COST_MODES = (("analytic", "解析", ""), ("level2", "二级", "_sdf_level2"), ("level3", "三级（默认）", "_sdf_level3"),
              ("all", "全部对走三级（诊断）", "_sdf_all"))


def timing_rows(log: pathlib.Path) -> dict:
    """label -> {column: (median, minimum, maximum)} from kernel_timing's table at the end of its log."""
    import re
    if not log.exists():
        return {}
    table = [line for line in log.read_text(encoding="utf-8", errors="replace").splitlines() if line.startswith("|")]
    if len(table) < 3:
        return {}
    header = [cell.strip() for cell in table[0].strip("|").split("|")]
    out = {}
    for line in table[2:]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        values = {}
        for name, cell in zip(header[1:], cells[1:]):
            match = re.match(r"([0-9.]+) \(([0-9.]+)-([0-9.]+)\)", cell)
            if match:
                values[name] = tuple(float(match.group(index)) for index in (1, 2, 3))
        out[cells[0]] = values
    return out


def cost_table(arguments) -> int:
    """The cost: the per-step GPU time of the four pair geometries on the same particles (kernel_timing, 3 rounds
    interleaved), the flagged pairs' share, the texture's memory and the near-wall pipelines' registers. The line:
    level 3 at most 5 % slower than analytic over the whole step."""
    registers_path = CACHE / "registers.json"
    register_counts = json.loads(registers_path.read_text(encoding="utf-8")) if registers_path.exists() else {}
    timing = ROUND / "remote" / "timing"      # measured on the remote 5090 (alone on its card), pulled here
    lines = ["| 算例 | 交点 | 每步（µs）：三轮的中位数（最小–最大） | 对解析 | 带标记的对 / 带标记的壁面粒子 | 纹理（texel 数，显存） | "
             "近壁管线的寄存器：融合遍 / 受力 | 线（三级比解析慢 ≤ 5 %） |", "|---|" + "---|" * 7]
    record = {}
    for key, label, base in COST_SETS:
        steps = timing_rows(timing / f"{key}_step.log")
        share_path = CACHE / f"flag_share_{key}.json"
        if share_path.exists():
            share = json.loads(share_path.read_text(encoding="utf-8"))
        else:
            share = flagged_pair_share(base + "_sdf_level3")
            save(share_path.name, share)
        reference = steps.get("analytic", {}).get("step_total")
        for mode, mode_label, suffix in COST_MODES:
            value = steps.get(mode, {}).get("step_total")
            counts = register_counts.get(base + suffix, {})
            registers_cell = (f"{counts.get('correction_density_all_split_near_wall', '?')} / "
                              f"{counts.get('force_all_split_near_wall', '?')}") if counts else "—"
            if value is None:
                lines.append(f"| {label} | {mode_label} | 没测 | | | | {registers_cell} | |")
                continue
            ratio = value[0] / reference[0] if reference else float("nan")
            record[f"{key}_{mode}"] = {"step": value, "ratio": ratio}
            flagged = ("—" if mode == "analytic" else
                       {"level2": "0（都不取）", "all": "100 %（都取）"}.get(
                           mode, f"{100 * share['pair_share']:.1f} % / {100 * share['wall_share']:.1f} %"))
            texture = ("—" if mode == "analytic" else
                       f"{share['texels'][0]} × {share['texels'][1]} × {share['texels'][2]}，{share['bytes'] / 2 ** 20:.2f} MiB")
            verdict = ""
            if mode == "level3":
                verdict = "过" if ratio <= 1.05 else "**没过**"
            lines.append(f"| {label} | {mode_label} | {value[0]:.1f}（{value[1]:.1f}–{value[2]:.1f}） | "
                         + ("—" if mode == "analytic" else f"{100 * (ratio - 1):+.1f} %")
                         + f" | {flagged} | {texture} | {registers_cell} | {verdict} |")
        kernels = timing_rows(timing / f"{key}_kernel.log")
        if kernels:
            record[f"{key}_kernels"] = kernels
            names = [name for name in next(iter(kernels.values())) if name not in ("step_total", "frame_total")]
            lines.append(f"| {label} | 分核（µs，另一趟，按核打点） | " + "；".join(
                f"{mode_label}：" + "、".join(f"{name} {kernels[mode][name][0]:.0f}" for name in names if name in kernels.get(mode, {}))
                for mode, mode_label, _ in COST_MODES if mode in kernels) + " | | | | | |")
    write_table("cost.md", lines + [
        "", "`kernel_timing.py`（一张卡，按步打点，三轮交错，各轮重新加载）；立方体 2000 步（前 1000 步不计），圆柱 4000 步（前 2000 步不计）。"
            "在远端的 RTX 5090 上测（驱动 610.88；A1、A2 的远端运行结束之后，这张卡上没有别的运行；冻结的 d758364）。"
            "同一组粒子（解析图元生成），只换交点的算法。带标记的对：初始粒子里随机 2 万个近壁流体粒子的所有距离 < h 的流–壁对中，壁面粒子带标记的比例。"])
    save("cost.json", record)
    return 0


def dual_table(arguments) -> int:
    """The two-card run: the turned N = 50 cube from a mesh (box_run to t = 2), one card against two (K = 2)."""
    directory = ROUND / "dual" / "box_run"
    lines = ["| 运行 | 卡 | 到 t | 动能（末） | 粒子数（全程出现过的值） | 各溢出计数的全程最大值 | 回退 | 步 / 秒 |", "|---|" + "---|" * 7]
    energies = {"single": [], "dual": []}
    record = {}
    for path in sorted(directory.glob("*_r*")):
        rows = series_rows(path)
        if not rows or not (path / "summary.json").exists():
            continue
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        kind = path.name.split("_")[0]
        overflow = max(int(float(row[key])) for row in rows for key in row if key.startswith("overflow"))
        alive = sorted({int(row["alive"]) for row in rows})
        energy = float(rows[-1]["kinetic_energy"])
        energies[kind].append(energy)
        record[path.name] = {"energy": energy, "alive": alive, "overflow": overflow,
                             "rate": float(summary["steps_per_second"])}
        lines.append(f"| {path.name} | {'两张（K = 2）' if kind == 'dual' else '一张（无显示的 5090）'} | {float(rows[-1]['time']):.2f} | "
                     f"{energy:.5f} | {'、'.join(f'{count:,}' for count in alive)} | {overflow} | "
                     f"{max(int(row['gradient_fallbacks']) for row in rows)} | {summary['steps_per_second']:.0f} |")
    single, dual = np.array(energies["single"]), np.array(energies["dual"])
    notes = []
    if single.size > 1 and dual.size > 0:
        spread = 100.0 * (single.max() - single.min()) / single.mean()
        deviation = 100.0 * (dual - single.mean()) / single.mean()
        record["summary"] = {"single_mean": float(single.mean()), "single_std": float(single.std(ddof=1)),
                             "single_range_percent": float(spread), "dual_deviation_percent": deviation.tolist(),
                             "dual_mean_deviation_percent": float(100.0 * (dual.mean() - single.mean()) / single.mean())}
        notes = ["", f"单卡 {single.size} 次：动能 {single.mean():.5f} ± {single.std(ddof=1):.5f}（标准差），最大 − 最小 = {spread:.3f} %。"
                     f"双卡 {dual.size} 次对单卡均值：" + "、".join(f"{value:+.3f} %" for value in deviation)
                     + f"；双卡均值对单卡均值 {record['summary']['dual_mean_deviation_percent']:+.4f} %。"
                     + (f"以单卡的标准差计，双卡各次偏离 " + "、".join(f"{abs(value) / (100.0 * single.std(ddof=1) / single.mean()):.1f} σ"
                                                                    for value in deviation) + "。")]
    write_table("dual.md", lines + notes + [
        "", "`cavity3d_n50_rot30_walls_mesh`（网格定区域，12 个三角形），`box_run.py` 到 t = 2；双卡是 `--device 0,1`，"
            "每个分块的模拟器各建一张纹理（日志里有两行 `signed-distance texture`）。跑的时候两张卡上还有别的运行（不影响结果，只影响速度）。"])
    save("dual.json", record)
    return 0


def regression_table(arguments) -> int:
    """Section 4 items 1-4 from logs/geometry_p2/round6/regression."""
    from experiment.wall_crossing.general_geometry_regression import PHASE2_ROUND6_STATES
    out = ROUND / "regression"
    round5 = REPOSITORY_ROOT / "logs" / "geometry_p2" / "round5" / "regression"
    lines = ["| 项 | 内容 | 结果 | 判读 |", "|---|---|---|---|"]
    ok = True
    spirv = json.loads((out / "spirv.json").read_text(encoding="utf-8")) if (out / "spirv.json").exists() else None
    if spirv:
        same = spirv["changed"] == 0 and spirv["gone"] == 0
        ok &= same
        lines.append(f"| 1 | SPIR-V 对起点（30416e5 的工作树，着色器与 13b8efe 相同） | 相同 {spirv['identical']}（simple / adami 的 "
                     f"{spirv['identical_non_crossing']} 个在内），改 {spirv['changed']}、少 {spirv['gone']}、新 {spirv['new']}"
                     "（12 个 `_mesh`、8 个 `force_*_wall_volume`、1 个 `fluid_relax_wall_volume`） | "
                     + ("过" if same else "**没过**") + " |")

    def compare(first_path, second_path):
        first, second = np.load(first_path), np.load(second_path)
        different = [key for key in first.files if key not in second.files or first[key].dtype != second[key].dtype
                     or first[key].shape != second[key].shape or first[key].tobytes() != second[key].tobytes()]
        extra = sorted(set(second.files) - set(first.files))
        return len({key.split("|")[0] for key in first.files}), len(first.files), different, extra
    final = "本轮最终的求解器代码（4652661，加了壁面体积的两个开关之后）"
    for label, first, second, extras_allowed in (
            ("以前各轮的点阵填充算例（第五轮回归的 185 个），第五轮的最终代码（0b55565，到 13b8efe 没有改 `experiment/v7` 的代码）"
             "与跑网格实验的 d758364 各加载一次", round5 / "dumps_final.npz", out / "dumps_run.npz", False),
            ("同上 185 个，对" + final, round5 / "dumps_final.npz", out / "dumps_final.npz", False),
            ("第五轮的 12 个新算例，对 d758364", round5 / "dumps_round5_final.npz", out / "dumps_round5_run.npz", False),
            ("第五轮的 12 个新算例，对" + final, round5 / "dumps_round5_final.npz", out / "dumps_round5_final.npz", False),
            ("本轮 30416e5 的 2 个算例（CFL 0.0375），30416e5 与 d758364 各加载一次", out / "dumps_first_base.npz",
             out / "dumps_first_run.npz", False),
            ("同上 2 个，30416e5 对" + final, out / "dumps_first_base.npz", out / "dumps_first_final.npz", False),
            ("本轮的 38 个新算例（网格、纹理和它们的解析参照），跑实验的 d758364 与 a0225f3（网格核心模块在 d758364 之后改过一处）"
             "各加载一次", out / "dumps_round6_run.npz", out / "dumps_round6_a0225f3.npz", False),
            ("同上 38 个，d758364 对" + final + "（最终代码另有壁面体积实验的 4 个新算例，没有更早的加载可比）",
             out / "dumps_round6_run.npz", out / "dumps_round6_final.npz", True)):
        if not (first.exists() and second.exists()):
            lines.append(f"| 2 | {label} | 没做 | 没判 |")
            ok = False
            continue
        cases, arrays, different, extra = compare(first, second)
        if extras_allowed:
            extra = []
        passed = not different and not extra
        ok &= passed
        lines.append(f"| 2 | {label} | {cases} 个算例、{arrays:,} 个数组，逐字节相同 {arrays - len(different):,}，不同 {len(different)}"
                     + (f"：{', '.join(different[:6])}" if different else "") + (f"；多出 {len(extra)}" if extra else "")
                     + " | " + ("过" if passed else "**没过**") + " |")
    frozen = json.loads((out / "frozen.json").read_text(encoding="utf-8")) if (out / "frozen.json").exists() else None
    if frozen:
        rows = {label: sum(field["rows"] for comparison in entry.values() for field in comparison.values())
                for label, entry in frozen.items()}
        passed = all(value == 0 for value in rows.values())
        ok &= passed
        lines.append("| 3 | 旧写法盒子的冻结状态（基准两次、本轮两次、基准对本轮，五个场） | "
                     + "；".join(f"{label}：不同的行 {value}" for label, value in rows.items()) + " | "
                     + ("过" if passed else "**没过**") + " |")
    results = []
    for label, case in PHASE2_ROUND6_STATES:
        path = out / f"coverage_{label}.out"
        text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        rows = [line for line in text.splitlines() if line.startswith("| |")]
        passed = (len(rows) == 3 and all(" 0, 0, 0 |" in row for row in rows[:2])
                  and all(row.rstrip().endswith("逐位相同 |") for row in rows))
        results.append((label, case, passed, len(rows) == 3))
    done = [entry for entry in results if entry[3]]
    covered = all(passed for _, _, passed, _ in results)
    ok &= covered
    lines.append(f"| 4 | 本轮新算例的覆盖检查 {len(results)} 个（拆分、只近墙各 3 次不漏行且逐位相同；整个冻结评估 2 次逐位相同） | "
                 f"做完 {len(done)} 个，其中 {sum(passed for _, _, passed, _ in done)} 个过"
                 + ("" if len(done) == len(results) else "；没做完：" + "、".join(f"`{case}`" for _, case, _, finished in results if not finished))
                 + ("" if all(passed for _, _, passed, _ in done) else "；**没过**：" + "、".join(f"`{case}`" for _, case, passed, finished in results if finished and not passed))
                 + " | " + ("过" if covered else ("**没过**" if any(not passed for _, _, passed, _ in done) else "没做完")) + " |")
    write_table("regression.md", lines)
    save("regression.json", {"ok": bool(ok), "coverage": [(case, passed, finished) for _, case, passed, finished in results]})
    return 0 if ok else 1


def prism_table(arguments) -> int:
    """2.1 / the written brief's section 2: the lattice-walled hexagonal prism with the volume constraint on and off,
    each sampled every 100 steps from the start to the collapse (logs/geometry_p2/round6/prism_check/run4.sh and
    run3.sh): the mean pressure and the share of particles at negative pressure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiment.wall_crossing.thesis_check import set_font
    set_font(plt)
    scale = 1000.0 * 10.0 * 0.5 * math.sqrt(3.0)          # rho g H, H = the hexagon's width across the flats
    runs = {"on": ("体积约束开", "prism_constraint_fine", "#1f3b73"), "off": ("体积约束关", "prism_no_constraint_fine", "#e76f51")}
    series, record = {}, {}
    for key, (label, name, _) in runs.items():
        rows = series_rows(ROUND / "prism_check" / "box_run" / name)
        if not rows:
            print("no series for", name)
            return 1
        log = (ROUND / "prism_check" / f"{name}.out").read_text(encoding="utf-8", errors="replace")
        lost = re.search(r"lost particles at step (\d+): \d+ non-finite rows, alive (\d+)", log)
        series[key] = {"time": np.array([float(row["time"]) for row in rows]),
                       "pressure": np.array([float(row["pressure_mean"]) for row in rows]),
                       "negative": np.array([float(row["pressure_negative_fraction"]) for row in rows]),
                       "density": np.array([float(row["density_mean"]) for row in rows]) - 1000.0,
                       "below": np.array([int(row["below_floor_count"]) for row in rows]),
                       "outside": np.array([int(row["outside_box_count"]) for row in rows]),
                       "alive": np.array([int(row["alive"]) for row in rows]),
                       "timestep": float(rows[1]["time"]) / max(int(rows[1]["step"]), 1),
                       "lost_step": int(lost.group(1)) if lost else None, "lost_alive": int(lost.group(2)) if lost else None}
        record[key] = {name_: (value.tolist() if isinstance(value, np.ndarray) else value)
                       for name_, value in series[key].items()}
    lines = ["| t | 约束开：平均压力（Pa） | ÷ ρgH | 负压粒子的比例 | 平均密度 − ρ₀ | 下限以内 / Ω 之外 | "
             "约束关：平均压力（Pa） | ÷ ρgH | 负压粒子的比例 | 平均密度 − ρ₀ | 下限以内 / Ω 之外 |", "|---|" + "---|" * 10]
    count = max(len(series["on"]["time"]), len(series["off"]["time"]))
    for index in range(count):
        if index % 5 and index < count - 2:
            continue
        cells = []
        moment = None
        for key in ("on", "off"):
            data = series[key]
            if index < len(data["time"]):
                moment = float(data["time"][index])
                cells += [f"{data['pressure'][index]:.0f}", f"{data['pressure'][index] / scale:+.3f}",
                          f"{100 * data['negative'][index]:.1f} %", f"{data['density'][index]:+.4f}",
                          f"{data['below'][index]} / {data['outside'][index]}"]
            else:
                cells += ["（已丢粒子）", "", "", "", ""]
        lines.append(f"| {moment:.3f} | " + " | ".join(cells) + " |")
    notes = ["", "`hydrostatic_3d_hexagonal_prism`（点阵 + `standoff`、不松弛；39,175 个流体粒子），`box_run.py`，每 100 步取一次样"
                 "（表里每 5 个取 1 个）。ρgH 用六边形对边的距离 H = 0.866。两个探针算例把整理间隔从 1000 步改成 100 步（取样跟着整理间隔走）；"
                 "约束开的那个把约束的更新间隔写成原来的 0.12（1000 步），其余不变。"]
    for key, (label, _, _) in runs.items():
        data = series[key]
        if data["lost_step"] is not None:
            notes.append(f"{label}：最后一个完整的样本在 t = {data['time'][-1]:.3f}；第 {data['lost_step']:,} 步"
                         f"（t = {data['lost_step'] * data['timestep']:.3f}）检查时只剩 {data['lost_alive']:,} 个粒子，运行停下。")
    write_table("prism_pressure.md", lines + notes)
    figure_, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    for key, (label, _, colour) in runs.items():
        data = series[key]
        axes[0].plot(data["time"], data["pressure"] / scale, color=colour, linewidth=2.0, label=label)
        axes[1].plot(data["time"], 100.0 * data["negative"], color=colour, linewidth=2.0, label=label)
        for axis, values in ((axes[0], data["pressure"] / scale), (axes[1], 100.0 * data["negative"])):
            axis.plot(data["time"][-1], values[-1], marker="x", color=colour, markersize=7, markeredgewidth=2.0)
    axes[0].set_ylabel("平均压力 / ρgH")
    axes[1].set_ylabel("压力为负的粒子（%）")
    for axis in axes:
        axis.set_xlabel("t")
        axis.grid(True, color="#e3e3e3", linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(fontsize=8, frameon=False, title="× = 最后一个样本，之后丢粒子", title_fontsize=7)
    axes[0].set_title("点阵壁面的正六棱柱：起步到崩溃", fontsize=10)
    axes[1].set_title("负压粒子所占的比例", fontsize=10)
    figure_.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_.savefig(FIGURES / "prism_pressure.png", dpi=160)
    plt.close(figure_)
    (FIGURES / "prism_pressure.csv").write_text(
        "constraint,time,pressure_mean,negative_fraction,density_mean_minus_rest\n" + "\n".join(
            f"{key},{t:.4f},{p:.4f},{n:.5f},{d:.5f}" for key in ("on", "off")
            for t, p, n, d in zip(series[key]["time"], series[key]["pressure"], series[key]["negative"],
                                  series[key]["density"])) + "\n", encoding="utf-8", newline="\n")
    save("prism_pressure.json", record)
    return 0


# ------------------------------------------------------------------------------------------------ the wall-volume experiment
WALL_VOLUME = ROUND / "wall_volume2"           # the written brief's version (4652661)
WALL_VOLUME_FIRST = ROUND / "wall_volume"      # the first version (a0225f3): A after the relaxation, B in force only
WALL_VOLUME_SWITCHES = (("off", "都关（规则 7 现在的做法）"), ("a", "A：壁面体积 = 沿层间距 × Δx"),
                        ("b", "B：壁面段的位移修正用壁面记录的体积"), ("ab", "A 和 B 都开"))
WALL_VOLUME_CASE = "hydrostatic_2d_hexagon_layered_structured"


def wall_volume_case(key: str) -> str:
    return WALL_VOLUME_CASE if key == "off" else f"{WALL_VOLUME_CASE}_wall_volume_{key}"


def wall_volume_state(key: str, root: pathlib.Path = None) -> pathlib.Path:
    """The restart state at t = 9.9 of the run with fluid frames (round 5's 2.2 command)."""
    from experiment.wall_crossing import geometry_p2_round5 as round5
    if key == "off":
        return round5.late_state("structured")
    return (root or WALL_VOLUME) / "diagnosis" / "box_run" / f"hexagon_{key}" / "checkpoints" / "c0000330000.npz"


def wall_volume_diagnosis(key: str, device: int) -> dict | None:
    """Round 5's diagnosis on the t = 9.9 state of one switch setting: near the two bottom vertices (within 4 dx),
    |b| = |h sum_j V_j grad W_ij| and its fluid and wall parts (the walls with the record's volumes), and for the five
    fastest particles there the particle shift of one step against |v| dt (frozen_evaluate.py, this checkout)."""
    from experiment.wall_crossing import geometry_p2_round5 as round5
    state = wall_volume_state(key)
    if not state.exists():
        return None
    case = load_case(wall_volume_case(key))
    walls = case.wall_source.positions[:, :2].astype(np.float64)
    wall_volume = case.wall_source.volumes.astype(np.float64)
    with np.load(state) as archive:
        keep = archive["material"] == 0
        fluid = archive["position_voxel_id"][:, :2].astype(np.float64)[keep]
        mass = archive["velocity_mass"][:, 3].astype(np.float64)[keep]
        velocity = archive["velocity_mass"][:, :2].astype(np.float64)[keep]
        density = (archive["density_pressure"][:, 0].astype(np.float64) + float(archive["_stored_density_offset"]))[keep]
    near = np.flatnonzero(np.min(np.linalg.norm(fluid[:, None, :] - round5.VERTICES[None, :, :], axis=2), axis=1)
                          < round5.NEAR * round5.SPACING)
    b = round5.asymmetry(fluid, mass / density, walls, wall_volume, near)
    magnitude = {part: np.linalg.norm(b[part], axis=1) for part in ("all", "fluid", "wall")}
    entry = {"near": int(near.size), "wall_volume_minimum_over_uniform": float(wall_volume.min() / np.median(wall_volume)),
             **{f"b_{part}_max": float(magnitude[part].max()) for part in magnitude},
             **{f"b_{part}_rms": float(np.sqrt((magnitude[part] ** 2).mean())) for part in magnitude},
             "b_wall_minus_fluid_max": float((magnitude["wall"] - magnitude["fluid"]).max()),
             "b_wall_minus_fluid_mean": float((magnitude["wall"] - magnitude["fluid"]).mean()),
             "speed_max": float(np.linalg.norm(velocity[near], axis=1).max())}
    out = CACHE / f"wall_volume_evaluate_{key}.npz"
    if not out.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(REPOSITORY_ROOT / "experiment" / "wall_crossing" / "frozen_evaluate.py"), "--repo",
                   str(REPOSITORY_ROOT), "--case", str(CASES / wall_volume_case(key) / "case.yaml"), "--state", str(state),
                   "--device", str(device), "--out", str(out), "--sort-voxel-lists"]
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"})
        if completed.returncode != 0:
            raise RuntimeError(f"frozen_evaluate {key}: {completed.stdout[-1500:]} {completed.stderr[-1500:]}")
    with np.load(out) as evaluation, np.load(state) as archive:
        index = evaluation["row"] if "row" in evaluation.files else np.arange(evaluation["positions"].shape[0])
        rows = archive["material"][index] == 0
        positions = evaluation["positions"][:, :2][rows].astype(np.float64)
        shift = evaluation["shift"][:, :2][rows].astype(np.float64)
        acceleration = evaluation["acceleration"][:, :2][rows].astype(np.float64)
        row_velocity = archive["velocity_mass"][:, :2][index][rows].astype(np.float64)
    near_rows = np.flatnonzero(np.min(np.linalg.norm(positions[:, None, :] - round5.VERTICES[None, :, :], axis=2), axis=1)
                               < round5.NEAR * round5.SPACING)
    fastest = near_rows[np.argsort(np.linalg.norm(row_velocity[near_rows], axis=1))[::-1][:5]]
    timestep = 0.15 * round5.SUPPORT / 100.0
    speed = np.linalg.norm(row_velocity[fastest], axis=1)
    shift_length = np.linalg.norm(shift[fastest], axis=1)
    entry.update({"fastest_speed": speed.tolist(), "fastest_ratio": (shift_length / np.maximum(speed * timestep, 1e-30)).tolist(),
                  "fastest_cosine": ((row_velocity[fastest] * shift[fastest]).sum(axis=1)
                                     / np.maximum(speed * shift_length, 1e-30)).tolist(),
                  "fastest_acceleration": (np.linalg.norm(acceleration[fastest], axis=1) / round5.GRAVITY).tolist()})
    return entry


def wall_volume_table(arguments) -> int:
    """The wall-volume experiment (the written brief's section 4): the hexagon at rest with switches A and B (the
    speeds against the lattice walls', b near a bottom vertex, the fastest particles' shift) and Taylor-Couette
    R1/h = 10 with both."""
    from scipy import stats
    from experiment.wall_crossing import general_geometry_round7 as round7
    from experiment.wall_crossing import geometry_p2_round1 as round1
    from experiment.wall_crossing import thesis_check
    lattice = round1.hydrostatic_group(round1.LATTICE_HYDROSTATIC["hexagon"])
    record = {"lattice": lattice}

    def group(paths) -> dict | None:
        runs = [run for run in (round7.hydrostatic_summary(path / "summary.json") for path in paths) if run]
        done = [run for run in runs if not run["failed"]]
        if not done:
            return None
        return {"runs": done, "failed": len(runs) - len(done), "max": float(np.median([run["max"] for run in done])),
                "rms": float(np.median([run["rms"] for run in done]))}
    lines = ["| 开关 | 次数 | \\|v\\| 最大 / √(gH)（各次） | 中位数 | ÷ 点阵 | \\|v\\| rms（各次） | 中位数 | ÷ 点阵 | 压力误差 rms / ρgH |",
             "|---|" + "---|" * 8]
    for key, label in WALL_VOLUME_SWITCHES:
        paths = HEXAGON_REFERENCE if key == "off" else [WALL_VOLUME / "hydrostatic" / f"hexagon_{key}_r{run}" for run in (1, 2)]
        entry = group(paths)
        if entry is None:
            lines.append(f"| {label} | 0 | 没跑完 / 失败 |" + " |" * 6)
            continue
        entry.update({"max_ratio": entry["max"] / lattice["max_median"], "rms_ratio": entry["rms"] / lattice["rms_median"]})
        record[key] = entry
        lines.append(f"| {label} | {len(entry['runs'])}" + (f"（另 {entry['failed']} 次失败）" if entry["failed"] else "")
                     + " | " + "、".join(f"{run['max']:.2e}" for run in entry["runs"]) + f" | {entry['max']:.2e} | "
                     f"**{entry['max_ratio']:.2f}** | " + "、".join(f"{run['rms']:.2e}" for run in entry["runs"])
                     + f" | {entry['rms']:.2e} | {entry['rms_ratio']:.2f} | "
                     + "、".join(f"{100 * run['pressure']:.3f} %" for run in entry["runs"]) + " |")
    # the first version, for information
    for key, label in WALL_VOLUME_SWITCHES[1:]:
        entry = group([WALL_VOLUME_FIRST / "hydrostatic" / f"hexagon_{key}_r{run}" for run in (1, 2)])
        if entry is None:
            continue
        record[f"first_{key}"] = entry
        lines.append(f"| （第一版）{label} | {len(entry['runs'])} | " + "、".join(f"{run['max']:.2e}" for run in entry["runs"])
                     + f" | {entry['max']:.2e} | {entry['max'] / lattice['max_median']:.2f} | "
                     + "、".join(f"{run['rms']:.2e}" for run in entry["runs"]) + f" | {entry['rms']:.2e} | "
                     f"{entry['rms'] / lattice['rms_median']:.2f} | "
                     + "、".join(f"{100 * run['pressure']:.3f} %" for run in entry["runs"]) + " |")
    prediction = record.get("ab", {}).get("max_ratio")
    write_table("wall_volume_hexagon.md", lines + [
        "", f"点阵（第一期第六轮的两次）：|v| 最大的中位数 {lattice['max_median']:.2e}、均方根 {lattice['rms_median']:.2e} √(gH)。"
            "`hydrostatic.py` 到 t = 10，|v| 取最后五分之一时间段。“都关”是第四轮的三次（`hexagon_structured_r1–3`）。"
            "“第一版”是改任务书之前先做的实现（a0225f3）：A 的体积只进壁面记录（流体松弛不知道），B 只改 `force`；列出来只作参考。",
        "预言（A、B 都开时最大速度降到点阵的 1.2 倍以内）："
        + ("没跑完" if prediction is None else (f"{prediction:.2f} 倍，" + ("**成立**" if prediction <= 1.2 else "**不成立**"))) + "。"])
    # b near the vertex and the fastest five particles, the t = 9.9 state of one run with frames
    diagnosis_lines = ["| 开关 | 壁面体积最小 ÷ 统一值 | 顶点旁 \\|b\\| 最大：全部（流体部分，壁面部分） | 壁面部分 − 流体部分：最大 / 平均 | "
                       "\\|b\\| 均方根（全部） | 最快的 5 个粒子 \\|v\\|（m/s） | 它们的 \\|δr\\| / (\\|v\\|Δt) | cos(v, δr) | \\|a\\|/g |",
                       "|---|" + "---|" * 8]
    for key, label in WALL_VOLUME_SWITCHES:
        entry = wall_volume_diagnosis(key, arguments.device)
        if entry is None:
            diagnosis_lines.append(f"| {label} | 没有 t = 9.9 的状态 |" + " |" * 7)
            continue
        record[f"diagnosis_{key}"] = entry
        diagnosis_lines.append(
            f"| {label} | {entry['wall_volume_minimum_over_uniform']:.3f} | {entry['b_all_max']:.3f}（{entry['b_fluid_max']:.3f}，"
            f"{entry['b_wall_max']:.3f}） | {entry['b_wall_minus_fluid_max']:+.3f} / {entry['b_wall_minus_fluid_mean']:+.3f} | "
            f"{entry['b_all_rms']:.3f} | " + "、".join(f"{value:.4f}" for value in entry["fastest_speed"]) + " | "
            + "、".join(f"{value:.2f}" for value in entry["fastest_ratio"]) + " | "
            + "、".join(f"{value:+.3f}" for value in entry["fastest_cosine"]) + " | "
            + "、".join(f"{value:.1e}" for value in entry["fastest_acceleration"]) + " |")
    write_table("wall_volume_diagnosis.md", diagnosis_lines + [
        "", "各开关 1 次 `box_run.py` 到 t = 10（第五轮 2.2 的命令），取 t = 9.9 的状态；“都关”是第五轮的那一次。顶点旁 = 离下面两个 120° 顶点 "
            "4Δx 以内的流体粒子。b_i = h Σ_j V_j ∇W_ij（未修正的核梯度；流体 V = m/ρ，壁面 V = 壁面记录的体积），排列均匀时为零；"
            "“壁面部分 − 流体部分”是逐粒子的 |b_壁| − |b_流| 。δr = `frozen_evaluate.py` 在这个状态上算一步的位移修正；"
            "|δr| / (|v|Δt) ≈ 1 且 cos ≈ −1 就是位移修正每步把 v Δt 抵消掉（粒子被钉住）。"])
    # Taylor-Couette R1/h = 10, CFL 0.15, the structured walls: both off against both on
    couette_lines = ["| 开关 | 次数 | v_θ 的 L2 误差 ×10⁻⁴（各次） | 平均 ± 标准差 | 力矩误差 %（各次） | 平均 | 压力 L2 ×10⁻³（平均） | 粒子数守恒 |",
                     "|---|" + "---|" * 7]
    groups = {}
    for key, label in (("off", "都关（`structured` 壁面）"), ("ab", "A 和 B 都开")):
        runs = [entry for entry in (thesis_check.couette_entry(WALL_VOLUME / "couette", f"r10_{key}_r{run}")
                                    for run in (1, 2, 3)) if entry]
        if not runs:
            couette_lines.append(f"| {label} | 0 | 没跑完 |" + " |" * 5)
            continue
        velocity = np.array([1.0e4 * run["velocity"] for run in runs])
        torque = np.array([100.0 * run["torque"] for run in runs])
        groups[key] = {"velocity": velocity, "torque": torque}
        couette_lines.append(f"| {label} | {len(runs)} | " + "、".join(f"{value:.2f}" for value in velocity) + " | "
                             + (f"{velocity.mean():.2f} ± {velocity.std(ddof=1):.2f}" if len(runs) > 1 else f"{velocity.mean():.2f}")
                             + " | " + "、".join(f"{value:+.4f}" for value in torque) + f" | {torque.mean():+.4f} | "
                             f"{np.mean([1.0e3 * run['pressure'] for run in runs]):.2f} | "
                             f"{'是' if all(run['alive_constant'] for run in runs) else '**否**'} |")
    couette_lines.append("| 现在的默认（规则 1 的贴体壁面；论文核对 3.10 的三次） | 3 | 3.40、3.57、3.28 | 3.42 ± 0.14 | | −0.017 | | 是 |")
    couette_notes = ["", "2-D Taylor–Couette R₁/h = 10，CFL 0.15，到 t = 40，平均 35–40。A 只对 `structured` 的壁面有定义，所以两行都用 "
                         "`layered` + `structured` 的壁面（圆上各层等分，沿层间距与 Δx 只差 0.1 %，A 在这里几乎不改体积）；"
                         "最后一行是任务书给的“现在”的数（默认的贴体壁面）。"]
    if len(groups) == 2 and len(groups["off"]["velocity"]) > 1 and len(groups["ab"]["velocity"]) > 1:
        p_value = float(stats.ttest_ind(groups["ab"]["velocity"], groups["off"]["velocity"], equal_var=False).pvalue)
        record["couette"] = {"off": groups["off"]["velocity"].tolist(), "ab": groups["ab"]["velocity"].tolist(),
                             "torque_off": groups["off"]["torque"].tolist(), "torque_ab": groups["ab"]["torque"].tolist(),
                             "welch_p": p_value}
        couette_notes.append(f"都开对都关：v_θ 误差之比 {groups['ab']['velocity'].mean() / groups['off']['velocity'].mean():.2f}"
                             f"（Welch p = {p_value:.2f}），力矩误差之差 {groups['ab']['torque'].mean() - groups['off']['torque'].mean():+.4f} pp。")
    write_table("wall_volume_couette.md", couette_lines + couette_notes)
    save("wall_volume.json", record)
    return 0


def dual_slowdown_table(arguments) -> int:
    """The written brief's section 3, step 2: the two-card timing as claude/wall_store_report.md 11.7.3 ran it
    (logs/geometry_p2/round6/dual_slowdown/timing.sh), next to 11.7.3's and c40's numbers."""
    directory = ROUND / "dual_slowdown"

    def entry(name: str, label: str):
        path = directory / name / "summary.json"
        if not path.exists():
            return None
        summary = json.loads(path.read_text(encoding="utf-8"))
        item = summary["labels"].get(label)
        rate = item.get("steady_fps") if item else None
        if not rate or not rate.get("median"):
            # a run the bench's own closing check failed (adami in 3-D: vmax above the lid speed while the cavity
            # starts) is recorded as a failure although it ran: its steady rate from the logs
            rates = []
            for log in sorted((directory / name).glob(f"{label}_r*.log")):
                match = re.search(r"STEADY \(post-warmup \d+\): \d+ steps in [0-9.]+s = ([0-9.]+) fps",
                                  log.read_text(encoding="utf-8", errors="replace"))
                if match:
                    rates.append(float(match.group(1)))
            if not rates:
                return None
            rate = {"median": float(np.median(rates)), "minimum": min(rates), "maximum": max(rates)}
        return {"median": 1.0e6 / rate["median"], "fastest": 1.0e6 / rate["maximum"], "slowest": 1.0e6 / rate["minimum"],
                "rate": rate["median"], "steps": summary["max_steps"], "warmup": summary["warmup"], "rounds": summary["rounds"]}

    def cell(item) -> str:
        return "没测" if item is None else (f"{item['median']:,.1f}（{item['fastest']:,.1f}–{item['slowest']:,.1f}）；"
                                           f"{item['rate']:,.1f} 步每秒")
    rows = (("2-D 1000²，crossing", "838.2（837.7–839.1）", "1,033.7", entry("n1000_no_anatomy", "crossing"),
             entry("n1000_anatomy", "crossing")),
            ("2-D 1000²，simple", "896.9", "894.1", entry("n1000_no_anatomy", "simple"), None),
            ("2-D 1000²，adami", "—（没量过）", "1,057.8", entry("n1000_no_anatomy", "adami"), None),
            ("3-D 1M，crossing", "6,207.3（6,207.3–6,234.4）", "8,726.0", entry("c3d_no_anatomy", "crossing"), None),
            ("3-D 1M，simple", "6,553.1", "6,540.2", entry("c3d_no_anatomy", "simple"), None),
            ("3-D 1M，adami", "—（没量过）", "8,347.2", entry("c3d_no_anatomy", "adami"), None))
    lines = ["| 算例（两张 5090） | §11.7.3（µs，不带时间戳） | c40（µs，带时间戳） | 本次按 §11.7.3 原样（`--no-anatomy`）：µs 中位数（最快–最慢）；步速 | "
             "本次带时间戳（c40 的做法） |", "|---|---|---|---|---|"]
    record = {}
    for label, old, recent, plain, stamped in rows:
        record[label] = {"no_anatomy": plain, "anatomy": stamped}
        lines.append(f"| {label} | {old} | {recent} | {cell(plain)} | " + ("—" if stamped is None and "crossing" not in label
                                                                          else ("—" if stamped is None else cell(stamped))) + " |")
    gpu = directory / "gpu_before.txt"
    write_table("dual_slowdown.md", lines + [
        "", "`dual_timing.py`，`--device-map 0,1`，三轮交错；2-D 12,000 步（前 3,000 步不计），3-D 5,000 步（前 1,500 步不计）；稳态步速的倒数。"
            "冻结的工作树 `-p2r6vol2`（4652661；盒子路径的代码与标签 `crossing-wall-store-tuned` 相同）。开测前两张卡的状态："
            + ("；".join(line.strip() for line in gpu.read_text(encoding="utf-8").splitlines()) if gpu.exists() else "没记录")
            + "（序号、占用、显存、驱动、是否接显示器）。"])
    save("dual_slowdown.json", record)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("texture")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--points", type=int, default=200_000)
    sub.add_argument("--only", nargs="*", default=[])
    sub = commands.add_parser("pairs")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--fluid", type=int, default=30_000, help="at most this many near-wall fluid particles per case")
    sub.add_argument("--only", nargs="*", default=[])
    sub = commands.add_parser("generation")
    sub.add_argument("--only", nargs="*", default=[])
    sub.add_argument("--force", action="store_true")
    sub = commands.add_parser("registers")
    sub.add_argument("--device", type=int, default=1)
    sub.add_argument("--force", action="store_true")
    for name in ("couette", "cavity", "cube", "rest", "cost", "dual", "regression", "prism", "dual-slowdown"):
        commands.add_parser(name)
    sub = commands.add_parser("wall-volume")
    sub.add_argument("--device", type=int, default=1)
    arguments = parser.parse_args()
    return {"texture": texture_test, "pairs": pair_test, "generation": generation, "registers": registers,
            "couette": couette_table, "cavity": cavity_table, "cube": cube_table, "rest": rest_table,
            "cost": cost_table, "dual": dual_table, "regression": regression_table,
            "prism": prism_table, "wall-volume": wall_volume_table,
            "dual-slowdown": dual_slowdown_table}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
