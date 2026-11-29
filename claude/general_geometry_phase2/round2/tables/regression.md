| 项 | 内容 | 结果 |
|---|---|---|
| 5.1 | SPIR-V 对 6bbb4b4 | 相同 115，改了 0，新 0，少了 0（simple / adami 的 50 个全在相同里） | 过 |
| 5.2 | 第一期 + 第一轮的点阵填充算例 144 个，2,574 个数组（new） | 逐字节相同 2,574，不同 0 | 过 |
| 5.2 | 第一期 + 第一轮的点阵填充算例 144 个，2,574 个数组（final） | 逐字节相同 2,574，不同 0 | 过 |
| 5.3 | 旧盒子的冻结状态（base 两次、本轮两次、base 对本轮，五个场） | n250：不同的行 0；n50_3d：不同的行 0 | 过 |
| 5.4 | 锐角检查 | hydrostatic_2d_triangle 触发；hydrostatic_2d_square30 不触发；hydrostatic_2d_hexagon 不触发；taylor_couette_3d 不触发 | 过 |
| 5.5 | 新算例的覆盖检查 8 个（拆分、只近墙各 3 次不漏行且逐位相同，整个冻结评估 2 次逐位相同） | p2r2_fitted_flush_relax 过；p2r2_fitted_flush_relax_x1of3 过；p2r2_layered_standoff 过；p2r2_layered_standoff_x1of3 过；p2r2_n500_uniform_round 过；p2r2_n500_uniform_x1of3_round 过；p2r2_box_cylinder_counted 过；p2r2_triangle_default 过 | 过 |
