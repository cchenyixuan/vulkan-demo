"""
fluid_relax_v7.py - general geometry round 8 (claude/general_geometry_report.md 第八轮): lattice_fill.fluid_relax, a
particle relaxation before the run starts. Only positions move: the walls stay where the fitted generation put them, no
velocity, no density; the solver's own particle shifting (force.comp's PST with its R term, the walls in every sum)
drives each step, on the GPU (shaders/fluid_relax.comp, a module of its own; no solver module changes).

The loop (relax):
  - the moving set: the fluid particles closer than RELAX_BAND_SUPPORTS h to the wall (sigma of the fluid region); the
    rest is the regular lattice and stays (it is in every neighbour sum);
  - every iteration: sort fluid + walls into cells of size h (host), fluid_relax.comp gives every moving particle its
    PST shift s_i and kernel sum K_i, the step is gain x s_i cut to RELAX_STEP_LIMIT dx in length;
  - the guard: after the step a particle with sigma_k < RELAX_GUARD dx for a primitive k is pushed back along that
    primitive's normal to RELAX_GUARD dx (counted, every primitive, two sweeps for corners);
  - stop: the root mean square of the step over the moving set < RELAX_TOLERANCE dx, or RELAX_MAX_ITERATIONS steps.
The caller (case_loader_v7) then starts the fluid at rho0 with the case's velocities, the volume constraint's target
sum m / rho0.

The device: V7_FLUID_RELAX_DEVICE (the Vulkan device index of VulkanContextV7, discrete first; default 0). The result
is a host computation's: the same for every later run of the case on the same GPU model and driver (the sums run in a
fixed order).
"""

from __future__ import annotations

import math
import os
import pathlib
import struct
import time
from dataclasses import dataclass, field

import numpy as np

RELAX_BAND_SUPPORTS = 3.0          # move the fluid within 3 h of the wall
RELAX_STEP_LIMIT = 0.05            # dx, the largest step of one particle in one iteration
RELAX_GUARD = 0.1                  # dx, the smallest sigma_k after a step
RELAX_TOLERANCE = 1.0e-3           # dx, stop when the steps' root mean square is below
RELAX_MAX_ITERATIONS = 500
RELAX_GAIN = 3.0                   # the PST shift of one solver step x this (10 and 5 oscillate at the step limit on the
                                   # hexagon; 1 and 3 converge, 3 to the more even state; claude/general_geometry_report.md R8.1)
WORKGROUP = 64


@dataclass
class RelaxResult:
    positions: np.ndarray                          # (N, 3) float64, every fluid particle after the relaxation
    moving: np.ndarray                             # (N,) bool, the moving set
    iterations: int
    converged: bool
    step_rms_history: list = field(default_factory=list)       # dx, per iteration
    guard_history: list = field(default_factory=list)          # pushes per iteration
    guard_total: int = 0
    displacement_maximum: float = 0.0              # dx, |final - initial| over every particle
    kernel_sum_before: np.ndarray | None = None    # (N,) at every fluid particle
    kernel_sum_after: np.ndarray | None = None
    seconds: float = 0.0
    gpu_seconds: float = 0.0
    gain: float = RELAX_GAIN
    device_name: str = ""
    timing: dict = field(default_factory=dict)     # relax_fast: host seconds by part, the number of sorts


def kernel_coefficients(support: float, dimension: int) -> tuple:
    coefficient = 9.0 / (math.pi * support ** 2) if dimension == 2 else 495.0 / (32.0 * math.pi * support ** 3)
    return coefficient, coefficient / support


# phase 2 round 6, the wall-volume experiment: numerics.wall_crossing.wall_shift_volume wall runs the build whose
# shift (pass 2) takes every neighbour's own volume V_j (a wall's: what its record will hold; a fluid particle's: the
# fluid's, the same number as before) instead of the fluid's for all
WALL_VOLUME_SHADER = "fluid_relax_wall_volume.comp.spv"
# phase 2 round 9: wall_shift_volume relative: the shift weighs a wall by the fluid's volume x V_j / the walls' uniform
# volume (the walls packed with -V_j, spec const 18 = 1 / the uniform volume)
WALL_VOLUME_RELATIVE_SHADER = "fluid_relax_wall_volume_relative.comp.spv"


def _shift_shader(shift_wall_volume) -> str | None:
    """The module of a shift mode: False / None the plain one, True or "wall", "relative"."""
    if shift_wall_volume == "relative":
        return WALL_VOLUME_RELATIVE_SHADER
    return WALL_VOLUME_SHADER if shift_wall_volume else None


def _shift_setup(shift_wall_volume, constants: list, volumes: np.ndarray, fluid_count: int, wall_volume: float) -> None:
    """wall_shift_volume relative: the walls' packed volumes negated, spec const 18."""
    if shift_wall_volume == "relative":
        volumes[fluid_count:] = -volumes[fluid_count:]
        constants.append((18, "f", 1.0 / float(wall_volume)))


def _relax_volumes(fluid_count: int, wall_count: int, fluid_volume: float, wall_volume: float, wall_volumes) -> np.ndarray:
    """V_j of the packed particles: the fluid's volume, then the walls' (the wall material's uniform volume, or with
    lattice_fill.wall_volume local the per-wall volumes the wall records will hold)."""
    if wall_volumes is None:
        return np.concatenate([np.full(fluid_count, fluid_volume), np.full(wall_count, wall_volume)]).astype(np.float32)
    wall_volumes = np.asarray(wall_volumes, dtype=np.float64)
    if wall_volumes.shape[0] != wall_count:
        raise ValueError(f"fluid_relax: {wall_volumes.shape[0]:,} wall volumes for {wall_count:,} walls")
    return np.concatenate([np.full(fluid_count, fluid_volume), wall_volumes]).astype(np.float32)


class RelaxKernel:
    """fluid_relax.comp on one device; buffers sized once for (particles, cells, selves)."""

    def __init__(self, device_index: int, particles: int, cells: int, selves: int, constants: list,
                 shader_name: str | None = None):
        os.environ.setdefault("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation")
        import vulkan as vk
        from experiment.v7 import compile_shaders_v7
        from experiment.v7.utils.vulkan_context_v7 import VulkanContextV7
        self.vk = vk
        self.context = VulkanContextV7.create(device_index=device_index, enable_validation=False,
                                              application_name="fluid_relax_v7")
        device = self.context.device
        self.buffers = {}
        sizes = {"particles": 16 * particles, "cell_start": 4 * (cells + 1), "self_index": 4 * max(selves, 1),
                 "result": 16 * max(selves, 1), "parameters": 16}
        for binding, name in enumerate(("particles", "cell_start", "self_index", "result", "parameters")):
            # phase 2, round 1: the result is read back every iteration; in device-local (write-combined) memory the
            # CPU's reads cost ~48 ms per 2 MB, in host-cached memory almost nothing. Where a buffer lives does not
            # change what the shader computes.
            self.buffers[name] = self._buffer(sizes[name], binding, read_back=(name == "result"))
        spirv = pathlib.Path(compile_shaders_v7.V7_SPV_DIR) / (shader_name or "fluid_relax.comp.spv")
        code = spirv.read_bytes()
        bindings = [vk.VkDescriptorSetLayoutBinding(binding=binding, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                    descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT)
                    for binding in range(5)]
        self.set_layout = vk.vkCreateDescriptorSetLayout(device, vk.VkDescriptorSetLayoutCreateInfo(
            bindingCount=len(bindings), pBindings=bindings), None)
        self.pipeline_layout = vk.vkCreatePipelineLayout(device, vk.VkPipelineLayoutCreateInfo(
            setLayoutCount=1, pSetLayouts=[self.set_layout]), None)
        self.module = vk.vkCreateShaderModule(device, vk.VkShaderModuleCreateInfo(codeSize=len(code), pCode=code), None)
        blob = b"".join(struct.pack("<I" if kind == "u" else "<f", value) for _, kind, value in constants)
        entries = [vk.VkSpecializationMapEntry(constantID=constant, offset=4 * index, size=4)
                   for index, (constant, _, _) in enumerate(constants)]
        self._specialization_data = vk.ffi.new("uint8_t[]", blob)
        specialization = vk.VkSpecializationInfo(mapEntryCount=len(entries), pMapEntries=entries, dataSize=len(blob),
                                                 pData=self._specialization_data)
        stage = vk.VkPipelineShaderStageCreateInfo(stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=self.module,
                                                   pName="main", pSpecializationInfo=specialization)
        self.pipeline = vk.vkCreateComputePipelines(device, None, 1, [vk.VkComputePipelineCreateInfo(
            stage=stage, layout=self.pipeline_layout)], None)[0]
        self.pool = vk.vkCreateDescriptorPool(device, vk.VkDescriptorPoolCreateInfo(
            maxSets=1, poolSizeCount=1, pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=5)]), None)
        self.descriptor_set = vk.vkAllocateDescriptorSets(device, vk.VkDescriptorSetAllocateInfo(
            descriptorPool=self.pool, descriptorSetCount=1, pSetLayouts=[self.set_layout]))[0]
        writes = [vk.VkWriteDescriptorSet(dstSet=self.descriptor_set, dstBinding=binding, descriptorCount=1,
                                          descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                          pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=handle, offset=0, range=size)])
                  for handle, _, _, size, binding in self.buffers.values()]
        vk.vkUpdateDescriptorSets(device, len(writes), writes, 0, None)

    def _buffer(self, size: int, binding: int, read_back: bool = False):
        vk = self.vk
        device = self.context.device
        handle = vk.vkCreateBuffer(device, vk.VkBufferCreateInfo(size=size, usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                                 sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE), None)
        requirements = vk.vkGetBufferMemoryRequirements(device, handle)
        # device-local and host-visible (resizable BAR) when the device has it: the GPU reads its own memory; a buffer
        # the host reads back: host-cached
        type_index = self.context.find_memory_type(
            requirements.memoryTypeBits, vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT if read_back else vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
        memory = vk.vkAllocateMemory(device, vk.VkMemoryAllocateInfo(allocationSize=requirements.size,
                                                                     memoryTypeIndex=type_index), None)
        vk.vkBindBufferMemory(device, handle, memory, 0)
        mapped = vk.vkMapMemory(device, memory, 0, size, 0)
        return handle, memory, mapped, size, binding

    def write(self, name: str, array: np.ndarray) -> None:
        data = np.ascontiguousarray(array).view(np.uint8).ravel()
        _, _, mapped, size, _ = self.buffers[name]
        if data.size > size:
            raise ValueError(f"fluid_relax: {name} needs {data.size} bytes, the buffer has {size}")
        np.frombuffer(mapped, dtype=np.uint8, count=data.size)[:] = data

    def read_result(self, count: int) -> np.ndarray:
        _, _, mapped, _, _ = self.buffers["result"]
        return np.frombuffer(mapped, dtype=np.float32, count=4 * count).reshape(count, 4).copy()

    def dispatch(self, count: int) -> None:
        vk = self.vk
        device = self.context.device
        command = vk.vkAllocateCommandBuffers(device, vk.VkCommandBufferAllocateInfo(
            commandPool=self.context.command_pool, level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1))[0]
        vk.vkBeginCommandBuffer(command, vk.VkCommandBufferBeginInfo(flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
        vk.vkCmdBindPipeline(command, vk.VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline)
        vk.vkCmdBindDescriptorSets(command, vk.VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline_layout, 0, 1,
                                   [self.descriptor_set], 0, None)
        vk.vkCmdDispatch(command, (count + WORKGROUP - 1) // WORKGROUP, 1, 1)
        vk.vkEndCommandBuffer(command)
        self.context.submit_and_wait(command)
        vk.vkFreeCommandBuffers(device, self.context.command_pool, 1, [command])

    def close(self) -> None:
        vk = self.vk
        device = self.context.device
        vk.vkDestroyDescriptorPool(device, self.pool, None)
        vk.vkDestroyPipeline(device, self.pipeline, None)
        vk.vkDestroyShaderModule(device, self.module, None)
        vk.vkDestroyPipelineLayout(device, self.pipeline_layout, None)
        vk.vkDestroyDescriptorSetLayout(device, self.set_layout, None)
        for handle, memory, _, _, _ in self.buffers.values():
            vk.vkUnmapMemory(device, memory)
            vk.vkDestroyBuffer(device, handle, None)
            vk.vkFreeMemory(device, memory, None)
        self.context.destroy()


def _guard(geometry, positions: np.ndarray, floor: float, dimension: int) -> tuple:
    """Push every point with sigma_k < floor back along primitive k's normal to floor (two sweeps over the primitives,
    for the corners). (positions, pushes)."""
    from experiment.v7.utils.wall_geometry_v7 import primitive_gradient, primitive_signed_distance
    pushes = 0
    for _ in range(2):
        moved = False
        for primitive in geometry.primitives:
            sigma = primitive_signed_distance(primitive, positions)
            low = sigma < floor
            if not low.any():
                continue
            normal = primitive_gradient(primitive, positions[low])
            normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
            positions[low] += (floor - sigma[low])[:, None] * normal
            if dimension == 2:
                positions[:, 2] = 0.0
            pushes += int(low.sum())
            moved = True
        if getattr(geometry, "mesh_region", False):
            # phase 2, round 6: the mesh's part of the boundary (its signed distance and gradient)
            from experiment.v7.utils.wall_mesh_v7 import mesh_signed_distance_and_gradient
            sigma, normal = mesh_signed_distance_and_gradient(geometry, positions)
            low = sigma < floor
            if low.any():
                positions[low] += (floor - sigma[low])[:, None] * normal[low]
                if dimension == 2:
                    positions[:, 2] = 0.0
                pushes += int(low.sum())
                moved = True
        if not moved:
            break
    return positions, pushes


def relax(geometry, fluid_positions: np.ndarray, wall_positions: np.ndarray, fluid_volume: float, wall_volume: float,
          support: float, spacing: float, dimension: int, cfl: float, pst_main: float, pst_anti: float,
          regularization_xi: float, determinant_threshold: float, maximum_frobenius: float,
          device_index: int | None = None, gain: float = RELAX_GAIN, max_iterations: int = RELAX_MAX_ITERATIONS,
          log=print, wall_volumes: np.ndarray | None = None, shift_wall_volume=False) -> RelaxResult:
    from experiment.v7.utils.wall_geometry_v7 import membership
    started = time.perf_counter()
    if device_index is None:
        device_index = int(os.environ.get("V7_FLUID_RELAX_DEVICE", "0"))
    fluid = np.array(fluid_positions, dtype=np.float64)
    walls = np.asarray(wall_positions, dtype=np.float64)
    initial = fluid.copy()
    fluid_count, wall_count = fluid.shape[0], walls.shape[0]
    sigma = membership(geometry, fluid).min(axis=1)
    moving = sigma < RELAX_BAND_SUPPORTS * support
    moving_rows = np.flatnonzero(moving)
    # the cell grid over every particle (fluid + walls), cells of size h
    everything = np.concatenate([fluid, walls])
    lower = everything.min(axis=0) - 0.5 * support
    upper = everything.max(axis=0) + 0.5 * support
    grid = np.maximum(np.ceil((upper - lower) / support).astype(np.int64), 1)
    if dimension == 2:
        grid[2] = 1
    cells = int(grid.prod())
    coefficient, gradient_coefficient = kernel_coefficients(support, dimension)
    constants = [(0, "u", dimension), (1, "f", support), (2, "f", coefficient), (3, "f", gradient_coefficient),
                 (4, "f", spacing), (5, "f", cfl * pst_main * 2.0 * support * support), (6, "f", pst_anti),
                 (7, "f", regularization_xi), (8, "f", determinant_threshold), (9, "f", maximum_frobenius),
                 (10, "f", fluid_volume), (11, "u", int(grid[0])), (12, "u", int(grid[1])), (13, "u", int(grid[2])),
                 (14, "f", support), (15, "f", float(lower[0])), (16, "f", float(lower[1])), (17, "f", float(lower[2]))]
    volumes = _relax_volumes(fluid_count, wall_count, fluid_volume, wall_volume, wall_volumes)
    _shift_setup(shift_wall_volume, constants, volumes, fluid_count, wall_volume)
    kernel = RelaxKernel(device_index, fluid_count + wall_count, cells, fluid_count, constants,
                         shader_name=_shift_shader(shift_wall_volume))
    result = RelaxResult(positions=fluid, moving=moving, iterations=0, converged=False, gain=gain,
                         device_name=kernel.context.device_name)

    def cell_keys(points: np.ndarray) -> np.ndarray:
        index = np.clip(np.floor((points - lower) / support).astype(np.int64), 0, grid - 1)
        if dimension == 2:
            index[:, 2] = 0
        return (index[:, 0] * grid[1] + index[:, 1]) * grid[2] + index[:, 2]

    wall_keys = cell_keys(walls)

    def evaluate(rows: np.ndarray) -> np.ndarray:
        """(shift xyz, kernel sum) of fluid particles `rows` at the current positions."""
        keys = np.concatenate([cell_keys(fluid), wall_keys])
        order = np.argsort(keys, kind="stable")
        packed = np.empty((order.size, 4), dtype=np.float32)
        packed[:, :3] = np.concatenate([fluid, walls])[order]
        packed[:, 3] = volumes[order]
        cell_start = np.searchsorted(keys[order], np.arange(cells + 1)).astype(np.uint32)
        slot_of = np.empty(order.size, dtype=np.uint32)
        slot_of[order] = np.arange(order.size, dtype=np.uint32)
        kernel.write("particles", packed)
        kernel.write("cell_start", cell_start)
        kernel.write("self_index", slot_of[rows])
        kernel.write("parameters", np.array([rows.size, 0, 0, 0], dtype=np.uint32))
        gpu_started = time.perf_counter()
        kernel.dispatch(rows.size)
        result.gpu_seconds += time.perf_counter() - gpu_started
        return kernel.read_result(rows.size)

    try:
        all_rows = np.arange(fluid_count)
        result.kernel_sum_before = evaluate(all_rows)[:, 3].astype(np.float64)
        limit = RELAX_STEP_LIMIT * spacing
        for iteration in range(1, max_iterations + 1):
            output = evaluate(moving_rows)
            step = gain * output[:, :3].astype(np.float64)
            length = np.linalg.norm(step, axis=1)
            step *= np.minimum(1.0, limit / np.maximum(length, 1e-300))[:, None]
            before = fluid[moving_rows].copy()
            fluid[moving_rows] += step
            if dimension == 2:
                fluid[:, 2] = 0.0
            guarded, pushes = _guard(geometry, fluid[moving_rows], RELAX_GUARD * spacing, dimension)
            fluid[moving_rows] = guarded
            actual = fluid[moving_rows] - before
            rms = float(np.sqrt((actual ** 2).sum(axis=1).mean()) / spacing) if moving_rows.size else 0.0
            result.step_rms_history.append(rms)
            result.guard_history.append(pushes)
            result.guard_total += pushes
            result.iterations = iteration
            if iteration == 1 or iteration % 50 == 0:
                log(f"[fluid_relax] iteration {iteration}: step rms {rms:.3e} dx, guard pushes {pushes}")
            if rms < RELAX_TOLERANCE:
                result.converged = True
                break
        result.kernel_sum_after = evaluate(all_rows)[:, 3].astype(np.float64)
    finally:
        kernel.close()
    result.positions = fluid
    result.displacement_maximum = float(np.linalg.norm(fluid - initial, axis=1).max() / spacing)
    result.seconds = time.perf_counter() - started
    log(f"[fluid_relax] {'converged' if result.converged else 'stopped'} after {result.iterations} iterations "
        f"(step rms {result.step_rms_history[-1] if result.step_rms_history else 0:.3e} dx), {moving.sum():,} of "
        f"{fluid_count:,} fluid particles moving, guard pushes {result.guard_total}, largest displacement "
        f"{result.displacement_maximum:.4f} dx, {result.seconds:.1f} s ({result.gpu_seconds:.1f} s on "
        f"{result.device_name})")
    return result


# ------------------------------------------------------------------------------------------------ the fast engine
# General geometry phase 2, round 1 (claude/general_geometry_phase2_report.md 第一轮): the same relaxation (the same
# shader, PST, gain, step limit, guard, stop) with less host work per iteration, used with wall_layout layered only
# (relax above stays as it was, so every earlier case keeps its particles bit for bit):
#   - the cells are h + FAST_SKIN dx: the sort of one iteration serves the next ones while no particle has moved more
#     than half the skin since (a neighbour within h is then still within the 3^d cells the shader searches);
#   - between sorts only the moving particles' positions are written into the sorted array;
#   - the guard looks only at the moving particles that were within (RELAX_GUARD + FAST_SKIN) dx of a wall at the last
#     sort (the others cannot get below RELAX_GUARD dx before the next sort).
# The sums run in another order than relax's (other cells), so the result differs from relax's at the rounding level.
FAST_SKIN = 0.5                    # dx


def relax_fast(geometry, fluid_positions: np.ndarray, wall_positions: np.ndarray, fluid_volume: float,
               wall_volume: float, support: float, spacing: float, dimension: int, cfl: float, pst_main: float,
               pst_anti: float, regularization_xi: float, determinant_threshold: float, maximum_frobenius: float,
               device_index: int | None = None, gain: float = RELAX_GAIN, max_iterations: int = RELAX_MAX_ITERATIONS,
               log=print, wall_volumes: np.ndarray | None = None, shift_wall_volume=False) -> RelaxResult:
    from experiment.v7.utils.wall_geometry_v7 import membership
    started = time.perf_counter()
    if device_index is None:
        device_index = int(os.environ.get("V7_FLUID_RELAX_DEVICE", "0"))
    fluid = np.array(fluid_positions, dtype=np.float64)
    walls = np.asarray(wall_positions, dtype=np.float64)
    initial = fluid.copy()
    fluid_count, wall_count = fluid.shape[0], walls.shape[0]
    sigma = membership(geometry, fluid).min(axis=1)
    moving = sigma < RELAX_BAND_SUPPORTS * support
    moving_rows = np.flatnonzero(moving)
    skin = FAST_SKIN * spacing
    cell_size = support + skin
    everything = np.concatenate([fluid, walls])
    lower = everything.min(axis=0) - cell_size
    upper = everything.max(axis=0) + cell_size
    grid = np.maximum(np.ceil((upper - lower) / cell_size).astype(np.int64), 1)
    if dimension == 2:
        grid[2] = 1
    cells = int(grid.prod())
    coefficient, gradient_coefficient = kernel_coefficients(support, dimension)
    constants = [(0, "u", dimension), (1, "f", support), (2, "f", coefficient), (3, "f", gradient_coefficient),
                 (4, "f", spacing), (5, "f", cfl * pst_main * 2.0 * support * support), (6, "f", pst_anti),
                 (7, "f", regularization_xi), (8, "f", determinant_threshold), (9, "f", maximum_frobenius),
                 (10, "f", fluid_volume), (11, "u", int(grid[0])), (12, "u", int(grid[1])), (13, "u", int(grid[2])),
                 (14, "f", cell_size), (15, "f", float(lower[0])), (16, "f", float(lower[1])), (17, "f", float(lower[2]))]
    volumes = _relax_volumes(fluid_count, wall_count, fluid_volume, wall_volume, wall_volumes)
    _shift_setup(shift_wall_volume, constants, volumes, fluid_count, wall_volume)
    kernel = RelaxKernel(device_index, fluid_count + wall_count, cells, fluid_count, constants,
                         shader_name=_shift_shader(shift_wall_volume))
    result = RelaxResult(positions=fluid, moving=moving, iterations=0, converged=False, gain=gain,
                         device_name=kernel.context.device_name)
    timing = {"sort": 0.0, "write": 0.0, "step": 0.0, "guard": 0.0}
    state = {"packed": None, "slot_of": None, "since": None, "guarded": None, "sorts": 0}

    def cell_keys(points: np.ndarray) -> np.ndarray:
        index = np.clip(np.floor((points - lower) / cell_size).astype(np.int64), 0, grid - 1)
        if dimension == 2:
            index[:, 2] = 0
        return (index[:, 0] * grid[1] + index[:, 1]) * grid[2] + index[:, 2]

    def sort() -> None:
        sort_started = time.perf_counter()
        keys = np.concatenate([cell_keys(fluid), cell_keys(walls)])
        order = np.argsort(keys, kind="stable")
        packed = np.empty((order.size, 4), dtype=np.float32)
        packed[:, :3] = np.concatenate([fluid, walls])[order]
        packed[:, 3] = volumes[order]
        slot_of = np.empty(order.size, dtype=np.uint32)
        slot_of[order] = np.arange(order.size, dtype=np.uint32)
        kernel.write("cell_start", np.searchsorted(keys[order], np.arange(cells + 1)).astype(np.uint32))
        state.update(packed=packed, slot_of=slot_of, since=np.zeros((moving_rows.size, 3)), sorts=state["sorts"] + 1)
        near = membership(geometry, fluid[moving_rows]).min(axis=1) < (RELAX_GUARD + FAST_SKIN) * spacing
        state["guarded"] = np.flatnonzero(near)
        timing["sort"] += time.perf_counter() - sort_started

    def evaluate(rows: np.ndarray) -> np.ndarray:
        write_started = time.perf_counter()
        packed = state["packed"]
        packed[state["slot_of"][moving_rows], :3] = fluid[moving_rows]
        kernel.write("particles", packed)
        kernel.write("self_index", state["slot_of"][rows])
        kernel.write("parameters", np.array([rows.size, 0, 0, 0], dtype=np.uint32))
        timing["write"] += time.perf_counter() - write_started
        gpu_started = time.perf_counter()
        kernel.dispatch(rows.size)
        result.gpu_seconds += time.perf_counter() - gpu_started
        return kernel.read_result(rows.size)

    try:
        sort()
        all_rows = np.arange(fluid_count)
        result.kernel_sum_before = evaluate(all_rows)[:, 3].astype(np.float64)
        limit = RELAX_STEP_LIMIT * spacing
        for iteration in range(1, max_iterations + 1):
            if float(np.sqrt((state["since"] ** 2).sum(axis=1)).max(initial=0.0)) > 0.5 * skin:
                sort()
            output = evaluate(moving_rows)
            step_started = time.perf_counter()
            step = gain * output[:, :3].astype(np.float64)
            length = np.linalg.norm(step, axis=1)
            step *= np.minimum(1.0, limit / np.maximum(length, 1e-300))[:, None]
            if dimension == 2:
                step[:, 2] = 0.0
            fluid[moving_rows] += step
            timing["step"] += time.perf_counter() - step_started
            guard_started = time.perf_counter()
            guarded_rows = moving_rows[state["guarded"]]
            before_guard = fluid[guarded_rows].copy()
            fluid[guarded_rows], pushes = _guard(geometry, fluid[guarded_rows], RELAX_GUARD * spacing, dimension)
            actual = step
            actual[state["guarded"]] += fluid[guarded_rows] - before_guard
            timing["guard"] += time.perf_counter() - guard_started
            state["since"] += actual
            rms = float(np.sqrt((actual ** 2).sum(axis=1).mean()) / spacing) if moving_rows.size else 0.0
            result.step_rms_history.append(rms)
            result.guard_history.append(pushes)
            result.guard_total += pushes
            result.iterations = iteration
            if iteration == 1 or iteration % 50 == 0:
                log(f"[fluid_relax fast] iteration {iteration}: step rms {rms:.3e} dx, guard pushes {pushes}")
            if rms < RELAX_TOLERANCE:
                result.converged = True
                break
        sort()
        result.kernel_sum_after = evaluate(all_rows)[:, 3].astype(np.float64)
    finally:
        kernel.close()
    result.positions = fluid
    result.displacement_maximum = float(np.linalg.norm(fluid - initial, axis=1).max() / spacing)
    result.seconds = time.perf_counter() - started
    result.timing = dict(timing, sorts=state["sorts"])
    log(f"[fluid_relax fast] {'converged' if result.converged else 'stopped'} after {result.iterations} iterations "
        f"(step rms {result.step_rms_history[-1] if result.step_rms_history else 0:.3e} dx), {moving.sum():,} of "
        f"{fluid_count:,} fluid particles moving, guard pushes {result.guard_total}, largest displacement "
        f"{result.displacement_maximum:.4f} dx, {result.seconds:.1f} s ({result.gpu_seconds:.1f} s on "
        f"{result.device_name}; host: sorts {state['sorts']} {timing['sort']:.1f} s, writes {timing['write']:.1f} s, "
        f"steps {timing['step']:.1f} s, guard {timing['guard']:.1f} s)")
    return result
