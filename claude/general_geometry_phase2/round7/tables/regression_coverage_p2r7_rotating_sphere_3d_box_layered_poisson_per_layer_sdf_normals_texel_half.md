| p2r7_rotating_sphere_3d_box_layered_poisson_per_layer_sdf_normals_texel_half | 方式 | 写了 A_f⁻¹ 的行（基准 276,599） | 漏掉的行（整 warp） | 各次之间 A_f⁻¹ / A⁻¹ |
|---|---|---|---|---|
| | split（3 次） | 276,599, 276,599, 276,599 | 0, 0, 0 | 逐位相同 |
| | near_wall_only（3 次） | 276,599, 276,599, 276,599 | 0, 0, 0 | 逐位相同 |
| | 整个冻结评估（融合遍 + 受力，拆分），2 次 | | | 逐位相同 |
