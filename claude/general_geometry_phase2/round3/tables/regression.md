| 项 | 内容 | 结果 | 判读 |
|---|---|---|---|
| 1 | SPIR-V 对 db7eaf3 | 相同 115（simple / adami 的 50 个在内），改 0、新 0、少 0 | 过 |
| 2 | 以前各轮的点阵填充算例 152 个（第二轮的 144 个 + 第二轮新加的 8 个），基准与 ad25711 各加载一次 | 2,718 个数组，逐字节相同 2,718，不同 0 | 过 |
| 3 | 旧写法盒子的冻结状态（基准两次、本轮两次、基准对本轮，五个场） | n250：不同的行 0；n50_3d：不同的行 0 | 过 |
| 4 | 本轮新算例的覆盖检查 20 个（拆分、只近墙各 3 次不漏行且逐位相同；整个冻结评估 2 次逐位相同） | 20 个过 | 过 |

覆盖检查各算例：`cavity_2d_n250_box_lattice_layered_poisson` 过；`cavity_2d_n250_rot30_walls_layered_poisson` 过；`cavity_2d_n250_rot30_walls_translated_x1of3_layered_poisson` 过；`cavity_2d_n250_rot30_walls_smooth_lid_layered_poisson` 过；`cavity_2d_n250_rot45_walls` 过；`cavity_2d_n250_rot45_walls_smooth_lid` 过；`cavity_2d_n250_rot45_walls_layered_round` 过；`cavity_2d_n250_rot45_walls_layered_poisson` 过；`cavity_2d_n250_rot45_walls_smooth_lid_layered_poisson` 过；`hydrostatic_2d_hexagon_layered_poisson` 过；`hydrostatic_2d_triangle_layered_poisson` 过；`hydrostatic_2d_circle_layered_poisson` 过；`hydrostatic_2d_box_cylinder_layered_poisson` 过；`taylor_couette_2d_r10_layered_poisson` 过；`taylor_couette_2d_r20_layered_poisson` 过；`cavity3d_n50_rot30_walls_layered_poisson` 过；`cavity3d_n50_rot45_walls` 过；`cavity3d_n50_rot45_walls_layered_poisson` 过；`cavity3d_n100_rot30_walls_layered_poisson` 过；`taylor_couette_3d_layered_poisson` 过
