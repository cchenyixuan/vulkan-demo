| 项 | 内容 | 结果 | 判读 |
|---|---|---|---|
| 1 | SPIR-V 对 f1c9d93 | 相同 115（simple / adami 的 50 个在内），改 0、新 0、少 0 | 过 |
| 2 | 以前各轮的点阵填充算例 185 个（第四轮的 172 个 + 第四轮新加的 13 个；其中 17 个本轮写上了旧值；旧值的写入在 20e9103，所以基准 f1c9d93 加载的是没写旧值的文件，比较的是“新默认 + 旧值”与“旧默认”），基准 f1c9d93 与 0b55565 各加载一次 | 3,312 个数组，逐字节相同 3,312，不同 0 | 过 |
| 2 | 本轮的 12 个新算例（加载器的输出），跑实验的 20e9103 与 0b55565 各加载一次 | 207 个数组，逐字节相同 207，不同 0 | 过 |
| 3 | 旧写法盒子的冻结状态（基准两次、本轮两次、基准对本轮，五个场） | n250：不同的行 0；n50_3d：不同的行 0 | 过 |
| 4 | 本轮新算例的覆盖检查 12 个（拆分、只近墙各 3 次不漏行且逐位相同；整个冻结评估 2 次逐位相同） | 12 个过 | 过 |

覆盖检查各算例：`general_geometry/hydrostatic_2d_hexagon_default_rule7` 过；`general_geometry/hydrostatic_3d_hexagonal_prism` 过；`general_geometry/hydrostatic_3d_hexagonal_prism_default` 过；`general_geometry/hydrostatic_3d_hexagonal_prism_fitted_flush_relax` 过；`general_geometry/hydrostatic_2d_square30_fitted_flush_relax` 过；`general_geometry/hydrostatic_2d_box_half_spaces_fitted_flush_relax` 过；`general_geometry/taylor_couette_2d_r10_fitted_flush_relax_cfl0p075` 过；`general_geometry/taylor_couette_2d_r20_fitted_flush_relax_cfl0p075` 过；`general_geometry/taylor_couette_2d_r40_fitted_flush_relax_cfl0p075` 过；`lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing_pst0p05` 过；`lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing_pst0p02` 过；`lid_driven_cavity_2d_n250_xi0p001_eps0p0025_crossing_pst0p01` 过。自由面的两个新算例（`free_surface_box_simple_dambreak_*`）是 simple 壁面，没有 crossing 的墙，不做（同第二期第一轮）。
