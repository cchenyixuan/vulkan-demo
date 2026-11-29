| 项 | 内容 | 结果 | 判读 |
|---|---|---|---|
| 1 | SPIR-V 对 1537ac5（3baf6ec 和 7054ea4 时各查一次，都一样） | 相同 115（simple / adami 的 50 个在内），改 0、新 0、少 0 | 过 |
| 2 | 以前各轮的点阵填充算例 172 个（第三轮的 152 个 + 第三轮新加的 20 个），基准 1537ac5 与 3baf6ec（跑实验的代码）各加载一次 | 3,078 个数组，逐字节相同 3,078，不同 0 | 过 |
| 2 | 同上，基准与 7054ea4（最终代码，3-D 默认值改了，13 个算例写上了原来的值） | 3,078 个数组，逐字节相同 3,078，不同 0 | 过 |
| 2 | 本轮的 12 个新算例，3baf6ec 与 7054ea4 各加载一次（默认值改动不影响跑过的算例） | 216 个数组，逐字节相同 216，不同 0 | 过 |
| 3 | 旧写法盒子的冻结状态（基准两次、本轮两次、基准对本轮，五个场；3baf6ec 和 7054ea4 时各查一次） | n250：不同的行 0；n50_3d：不同的行 0 | 过 |
| 4 | 本轮新算例的覆盖检查 13 个（拆分、只近墙各 3 次不漏行且逐位相同；整个冻结评估 2 次逐位相同） | 13 个过 | 过 |

覆盖检查各算例：`cavity_2d_n250_rot30_walls_layered_structured` 过；`cavity_2d_n250_rot30_walls_translated_x1of3_layered_structured` 过；`cavity_2d_n250_rot30_walls_smooth_lid_layered_structured` 过；`cavity_2d_n250_rot45_walls_layered_structured` 过；`cavity_2d_n250_rot45_walls_smooth_lid_layered_structured` 过；`hydrostatic_2d_hexagon_layered_structured` 过；`hydrostatic_2d_circle_layered_structured` 过；`hydrostatic_2d_box_cylinder_layered_structured` 过；`taylor_couette_2d_r10_layered_structured` 过；`cavity3d_n50_rot30_walls_layered_poisson_per_layer` 过；`cavity3d_n50_rot45_walls_layered_poisson_per_layer` 过；`taylor_couette_3d_layered_poisson_per_layer` 过；`taylor_couette_3d_default_rule6` 过
