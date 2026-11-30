| p2r7_cavity3d_n50_rot30_walls_layered_poisson_per_layer_sdf_normals_texel_quarter | 方式 | 写了 A_f⁻¹ 的行（基准 77,840） | 漏掉的行（整 warp） | 各次之间 A_f⁻¹ / A⁻¹ |
|---|---|---|---|---|
| | split（3 次） | 77,840, 77,840, 77,840 | 0, 0, 0 | 逐位相同 |
| | near_wall_only（3 次） | 77,840, 77,840, 77,840 | 0, 0, 0 | 逐位相同 |
| | 整个冻结评估（融合遍 + 受力，拆分），2 次 | | | 逐位相同 |
