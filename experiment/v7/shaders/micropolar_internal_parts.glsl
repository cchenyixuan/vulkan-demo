// ============================================================================
// micropolar_internal_parts.glsl - DIAGNOSTIC (claude/momentum_balance_report.md, part 2): the fluid pairs' part of
// dv/dt of every particle, split by term. Included by force_lean.comp under #ifdef MICROPOLAR_INTERNAL_PARTS only (the
// *_micropolar_internal_parts builds, compile_shaders_v7.MICROPOLAR_INTERNAL_PARTS_VARIANTS; case.yaml
// physics.micropolar.internal_parts, off by default; 2-D). No other build sees this file.
//
// After force has written its outputs, the particle's fluid neighbours are walked once more and six sums are
// accumulated with the expressions of the force pass, each with M_i grad W_ij (corrected) and with grad W_ij (raw):
//
//   pressure   -V_j F_ji / rho_i  grad W
//   viscous    2 (D + 2) nu V_j (v_i - v_j) . r_ij / (r^2 + EPS_H_SQUARED)  grad W
//   coupling   c V_j (w_i - w_j) x grad W                                      (c curl w; 0 with c = 0)
//
// A loop of its own, not extra sums in force's loop: a second use of a force expression can change how the compiler
// rounds the first (force_lean.comp, the micropolar wall rows), and the run has to stay the same bit for bit.
// Walls are not in it (the read-out has them by body).
// ============================================================================

layout(std430, set = 0, binding = 22) buffer MicropolarInternalPartsBuffer {
    // per own particle slot p three vec4: [3 p] pressure, [3 p + 1] viscous, [3 p + 2] coupling, each
    // (corrected x, corrected y, raw x, raw y). Transient: not permuted, not transported, not in the restart state.
    vec4 micropolar_internal_parts[];
};

void write_internal_parts(uint self_particle_id) {
    MaterialParameters self_params = material_parameters[material[self_particle_id]];
    vec4  self_position_voxel_id = position_voxel_id[self_particle_id];
    vec2  self_position    = self_position_voxel_id.xy;
    ivec3 self_voxel_coord = own_coord_of(uint(round(self_position_voxel_id.w)));
    vec2  self_velocity    = velocity_mass[self_particle_id].xy;
    float self_mass        = velocity_mass[self_particle_id].w;
    vec2  self_density_pressure = read_density_pressure(self_particle_id);
    float self_density     = density_from_stored(self_density_pressure.x);
    float self_pressure    = self_density_pressure.y;
    float self_spin        = angular_velocity[self_particle_id].z;
    bool  near_surface     = density_gradient_kernel_sum[self_particle_id].w < 0.75;
    bool  pressure_sum_form = (self_pressure > 0.0 && PRESSURE_TERM_SUM_WHEN_COMPRESSED) || near_surface;
    float viscous_factor   = 2.0 * (float(DIMENSION) + 2.0) * self_params.viscosity;
    float coupling         = self_params.viscosity + self_params.viscosity_transfer;
    vec2 pressure_sum = vec2(0.0);
    vec2 viscous_sum  = vec2(0.0);
    vec2 spin_sum     = vec2(0.0);          // sum V_j (w_i - w_j) grad W_ij
    for (int delta_x = -1; delta_x <= 1; delta_x++) {
        for (int delta_y = -1; delta_y <= 1; delta_y++) {
            ivec3 neighbor_coord = self_voxel_coord + ivec3(delta_x, delta_y, 0);
            if (!in_own_grid(neighbor_coord)) continue;
            uint neighbor_voxel_id = own_voxel_id_of(neighbor_coord);
            uint neighbor_count = inside_particle_count[neighbor_voxel_id];
            for (uint slot_index = 0u; slot_index < neighbor_count; slot_index++) {
                uint neighbor_particle_id = inside_particle_index[neighbor_voxel_id * MAX_PARTICLES_PER_VOXEL + slot_index];
                if (neighbor_particle_id == INSIDE_SLOT_EMPTY) break;
                if (neighbor_particle_id == self_particle_id) continue;
                vec2 position_difference = self_position - position_voxel_id[neighbor_particle_id].xy;
                float distance = length(position_difference);
                if (distance >= SMOOTHING_LENGTH || distance < 1e-12) continue;
                vec2 neighbor_density_pressure = read_density_pressure(neighbor_particle_id);
                float neighbor_pressure = neighbor_density_pressure.y;
                float neighbor_volume = self_mass / density_from_stored(neighbor_density_pressure.x);
                vec2 kernel_gradient = evaluate_kernel_gradient(vec3(position_difference, 0.0), distance).xy;
                float pressure_combined = pressure_sum_form ? neighbor_pressure + self_pressure
                                                            : neighbor_pressure - self_pressure;
                vec2 velocity_difference = self_velocity - velocity_mass[neighbor_particle_id].xy;
                pressure_sum -= (neighbor_volume * pressure_combined / self_density) * kernel_gradient;
                viscous_sum  += (viscous_factor * neighbor_volume * dot(velocity_difference, position_difference)
                                 / (distance * distance + EPS_H_SQUARED)) * kernel_gradient;
                spin_sum     += (neighbor_volume * (self_spin - angular_velocity[neighbor_particle_id].z))
                              * kernel_gradient;
            }
        }
    }
    mat2 correction = USE_KCG_CORRECTION ? mat2(unpack_correction_inverse(self_particle_id)) : mat2(1.0);
    vec2 spin_sum_corrected = correction * spin_sum;
    micropolar_internal_parts[3u * self_particle_id]      = vec4(correction * pressure_sum, pressure_sum);
    micropolar_internal_parts[3u * self_particle_id + 1u] = vec4(correction * viscous_sum, viscous_sum);
    // w z x G = w (-G_y, G_x)
    micropolar_internal_parts[3u * self_particle_id + 2u] =
        coupling * vec4(-spin_sum_corrected.y, spin_sum_corrected.x, -spin_sum.y, spin_sum.x);
}
