"""
geometry_p2_round6.py - general geometry phase 2, round 6 (claude/general_geometry_phase2_report.md 第六轮): triangle
meshes, round 1. Tables and figures in claude/general_geometry_phase2/round6/.

    python -m experiment.wall_crossing.geometry_p2_round6 texture [--device 1]     G1: the texture against the exact sigma
    python -m experiment.wall_crossing.geometry_p2_round6 pairs [--device 1]       G2: s0, s1 against the exact crossing
    python -m experiment.wall_crossing.geometry_p2_round6 generation               B1: mesh against analytic generation
    python -m experiment.wall_crossing.geometry_p2_round6 prism                    2.1: the lattice prism's table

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

    def __init__(self, device: int):
        os.environ.setdefault("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation")
        from experiment.v7 import compile_shaders_v7
        from experiment.v7.utils.vulkan_context_v7 import VulkanContextV7
        self.vk = __import__("vulkan")
        shader_directory = pathlib.Path(compile_shaders_v7.V7_SHADER_DIR)
        self.temporary = tempfile.TemporaryDirectory()
        self.spirv_path = pathlib.Path(self.temporary.name) / "test_wall_mesh.spv"
        result = subprocess.run([compile_shaders_v7.GLSLC, "--target-env=vulkan1.2", "-O", "-I", str(shader_directory),
                                 str(shader_directory / "_test_wall_mesh.comp"), "-o", str(self.spirv_path)],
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

    def run(self, grid, pairs: np.ndarray, dimension: int, floor: float, refine: int) -> np.ndarray:
        """pairs (N, 2, 4) float32 -> results (N, 2, 4) float32 (see the shader's header)."""
        vk = self.vk
        device = self.context.device
        count = pairs.shape[0]
        image, image_memory, view, sampler = self._image(grid)
        inputs = self._buffer(pairs.nbytes, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              np.ascontiguousarray(pairs, dtype=np.float32).tobytes())
        result_size = count * 2 * 16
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
        results = np.frombuffer(mapped, dtype=np.float32, count=count * 8).copy().reshape(count, 2, 4)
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
            for name, mask in (("离特征棱超过 h", feature > support), ("离特征棱不到 h", feature <= support)):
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
            "两者的差来自硬件插值权重的位数。精确 σ = 到三角形 / 线段的精确带符号距离。最后一列前的“网格 − 解析”是网格（折线）本身对解析形状的误差。"])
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
    from scipy.spatial import cKDTree
    kernel = MeshKernel(arguments.device)
    rng = np.random.default_rng(SEED)
    lines = ["| 算例 | 组 | 对数 | s₀（二级）的误差 / Δx：中位数 / 95 % / 99 % / 最大 | s₁（三级）的误差 / Δx：中位数 / 95 % / 99 % / 最大 | "
             "默认（带标记的对走三级）：99 % / 最大 |", "|---|---|---|---|---|---|"]
    share_lines = ["| 算例 | 壁面粒子 | 离特征棱不到 h | " + " | ".join(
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
            errors = {}
            for key, refine in (("s0", 0), ("s1", 2), ("default", 1)):
                crossing = kernel.run(source.sdf, pairs, dimension, floor, refine)[:, 1, 1].astype(np.float64)
                errors[key] = np.abs(crossing - exact) * length / spacing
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
            # the flagged share of the walls against R_flag
            feature = surface.feature_distance(walls, geometry.mesh.feature_angle_degrees) < support
            radius = source.sdf.curvature_radius(np.asarray(source.nearest_points, dtype=np.float64))
            shares = [float((feature | (radius < value * support)).mean()) for value in FLAG_RADII]
            entry["flag_share"] = dict(zip([str(value) for value in FLAG_RADII], shares))
            entry["feature_share"] = float(feature.mean())
            share_lines.append(f"| {label} | {walls.shape[0]:,} | {100.0 * feature.mean():.1f} % | "
                               + " | ".join(f"{100.0 * share:.1f} %" for share in shares) + " |")
            record[name] = entry
    finally:
        kernel.close()
    write_table("pairs.md", lines + [
        "", "真实算例的初始粒子里所有距离 < h 的流体–壁面对（3-D 取近壁流体的一个随机子集）。s 是交点在连线 i → j 上的位置，"
            "s₀ = 只用第 2 步，s₁ = 所有对都再做第 3 步（诊断开关），“默认” = 只有带标记的壁面粒子的对做第 3 步；都由求解器的着色器函数在设备上算"
            "（`_test_wall_mesh.comp`，同一张纹理）。精确的 s = 连线离开解析区域 Ω 的位置（对 min_k σ_k 二分）。误差 = |s − s 精确| · |r_j − r_i| / Δx。"
            "圆和球的纹理来自折线 / 网格，所以误差里含折线本身对圆的偏差。"]
        + [""] + share_lines + ["", "带标记的壁面粒子所占的比例（离特征棱不到 h，或最近壁面点处的曲率半径 < R_flag；默认 R_flag = 5 h）。"])
    save("pairs.json", record)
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
    arguments = parser.parse_args()
    return {"texture": texture_test, "pairs": pair_test}[arguments.command](arguments)


if __name__ == "__main__":
    sys.exit(main())
