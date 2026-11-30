| p2r7_hydrostatic_2d_box_cylinder_layered_structured_wall_volume_ab | 方式 | 写了 A_f⁻¹ 的行（基准 10,415） | 漏掉的行（整 warp） | 各次之间 A_f⁻¹ / A⁻¹ |
|---|---|---|---|---|
| | split（3 次） | 10,415, 10,415, 10,415 | 0, 0, 0 | 逐位相同 |
| | near_wall_only（3 次） | 10,415, 10,415, 10,415 | 0, 0, 0 | 逐位相同 |
| | 整个冻结评估（融合遍 + 受力，拆分），2 次 | | | 逐位相同 |
