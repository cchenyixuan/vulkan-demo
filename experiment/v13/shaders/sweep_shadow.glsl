// ============================================================================
// sweep_shadow.glsl - the sorted neighbour copy of the one-sweep scheme (v17,
// V13_SWEEP_SHADOW=1). Included by the three sweep_shadow kernels only, after
// common.glsl / helpers.glsl, so no other module's SPIR-V changes.
//
// What a sweep reads of a neighbour (position, velocity, density) is copied
// once per step into two arrays ordered by voxel id, particles of one voxel
// next to each other, in the order of the voxel's list:
//
//   shadow_position[k]         = (x, y, z; particle id | SHADOW_BOUNDARY_BIT)
//   shadow_velocity_density[k] = (vx, vy, vz, density as stored)
//   shadow_density_pressure[k] = (density, pressure) of the same step's first sweep, for the second one
//                                (two-sweep step only: sweep_shadow_refresh.comp, which also puts an adami
//                                wall's dummy velocity into the entry's velocity)
//   voxel_base_offset[v]       = k of the first particle of own voxel v
//                                (the exclusive prefix sum of the own voxels'
//                                counts, the table the prefix defrag uses)
//
// Voxel ids run fastest along y, so the three voxels (y - 1, y, y + 1) of one
// (x, z) row are one contiguous run of the two arrays: a sweep visits nine runs
// per particle instead of 27 voxel lists, reads its candidates in memory order
// with no index in between, and its threads follow the same order, so
// neighbouring threads read the same runs whatever the pool order has become
// since the last defrag. The voxel lists themselves stay the persistent
// structure (update_voxel, ghost_send, install, defrag are unchanged); the copy
// is rebuilt from them every step by a counting pass, no sort.
//
// Own voxels only. Ghost voxels have no copy: the band next to a seam is swept
// by the list kernel after the ghost column has arrived, as before.
// ============================================================================

const uint SHADOW_BOUNDARY_BIT   = 0x80000000u;
const uint SHADOW_SCAN_BLOCK     = 1024u;          // voxels per block of the prefix scan

struct ShadowPosition {
    vec3 position;
    uint tag;                   // particle id | SHADOW_BOUNDARY_BIT; SHADOW_TAG_EMPTY for a hole of a voxel list
};                              // 16 B in std430
const uint SHADOW_TAG_EMPTY = 0xFFFFFFFFu;

layout(std430, set = 1, binding = 9) buffer ShadowPositionBuffer {
    ShadowPosition shadow_position[];
};
layout(std430, set = 1, binding = 10) buffer ShadowVelocityDensityBuffer {
    vec4 shadow_velocity_density[];
};
layout(std430, set = 1, binding = 12) buffer ShadowDensityPressureBuffer {
    vec2 shadow_density_pressure[];
};
layout(std430, set = 1, binding = 11) buffer ShadowBlockSumBuffer {
    // [b] = particles in the own voxels before block b (after the scan's second pass); the entry after the last
    // block = the number of own particles in the copy
    uint shadow_block_sum[];
};

uint shadow_first_own_voxel() {
    return LEADING_GHOST_VOXEL_COUNT + 1u;
}

uint shadow_own_voxel_count() {
    return extended_voxel_count() - LEADING_GHOST_VOXEL_COUNT - TRAILING_GHOST_VOXEL_COUNT;
}

uint shadow_block_count() {
    return (shadow_own_voxel_count() + SHADOW_SCAN_BLOCK - 1u) / SHADOW_SCAN_BLOCK;
}
