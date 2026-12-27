// ============================================================================
// halo_baseline.glsl - the buffers of the single-layer / two-exchange halo
// (V7_HALO_BASELINE=1; the comparison scheme of claude/v15_halo_baseline_plan.md).
// Included only by the HALO_BASELINE builds of ghost_send_lanes.comp and
// install_migrations.comp and by halo_density_send.comp / halo_density_apply.comp;
// the paper's modules do not know these bindings (set 3, 15-18: 10 is deep_wall_skip.glsl's record).
//
// One step is two frames. Frame 1 exchanges the seam column's replicas (rho_n)
// and the migrants; frame 2 exchanges the new (rho, P) of exactly those
// particles, so that the force of the band reads this step's density of the
// neighbour's column without recomputing it.
//
// Index space: one entry per ghost-pool slot of this slab, the leading pool
// first (halo_slot_index). A pool is [inner replicas | outer replicas (unused
// here) | migrants], as with two ghost layers.
//
//   halo_slot_pid       replica slot  -> the own particle this slab packed there (ghost_send, frame 1)
//                       migrant slot  -> the own pid the arriving migrant was installed at, 0 if it was not
//                                        (install_migrations, frame 1)
//   halo_outbox         what frame 2 sends: (rho, P) of halo_slot_pid's particle, same slot
//   halo_inbox          what frame 2 receives for the migrant slots: (rho, P) of this slab's former particles,
//                       at the slot they left through
//   halo_departed_slot  departed-pool slot -> halo_slot_index of the migrant slot that particle left through
// ============================================================================

layout(std430, set = 3, binding = 15) buffer HaloSlotPidBuffer {
    uint halo_slot_pid[];
};
layout(std430, set = 3, binding = 16) buffer HaloOutboxBuffer {
    vec2 halo_outbox[];
};
layout(std430, set = 3, binding = 17) buffer HaloInboxBuffer {
    vec2 halo_inbox[];
};
layout(std430, set = 3, binding = 18) buffer HaloDepartedSlotBuffer {
    uint halo_departed_slot[];
};

// direction 0 = leading, 1 = trailing (GHOST_DIRECTION of the per-direction pipelines)
uint halo_slot_index(uint direction, uint pool_slot) {
    return ((direction == 0u) ? 0u : LEADING_GHOST_POOL_SIZE) + pool_slot;
}
