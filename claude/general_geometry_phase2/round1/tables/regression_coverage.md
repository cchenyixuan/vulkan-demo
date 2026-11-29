| 覆盖状态 | 算例 | 基准写的行 | 拆分 3 次：漏掉 | 只跑近壁 3 次：漏掉 | 各次之间 | 整个冻结评估 2 次 |
|---|---|---|---|---|---|---|
| p2_n250_box_sharp | `cavity_2d_n250_box_lattice_layered_sharp` | 7,761 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n250_box_round | `cavity_2d_n250_box_lattice_layered_round` | 7,724 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n250_uniform_sharp | `cavity_2d_n250_rot30_walls_layered_sharp` | 7,720 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n250_uniform_round | `cavity_2d_n250_rot30_walls_layered_round` | 7,722 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n250_uniform_x1of3_sharp | `cavity_2d_n250_rot30_walls_translated_x1of3_layered_sharp` | 7,677 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n250_uniform_x1of3_round | `cavity_2d_n250_rot30_walls_translated_x1of3_layered_round` | 7,685 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n250_smooth_sharp | `cavity_2d_n250_rot30_walls_smooth_lid_layered_sharp` | 7,704 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n250_smooth_round | `cavity_2d_n250_rot30_walls_smooth_lid_layered_round` | 7,720 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n500_smooth_sharp | `cavity_2d_n500_rot30_walls_smooth_lid_layered_sharp` | 15,629 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n500_smooth_round | `cavity_2d_n500_rot30_walls_smooth_lid_layered_round` | 15,644 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_hexagon_sharp | `hydrostatic_2d_hexagon_layered_sharp` | 5,840 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_hexagon_round | `hydrostatic_2d_hexagon_layered_round` | 5,884 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_triangle_sharp | `hydrostatic_2d_triangle_layered_sharp` | 5,651 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_triangle_round | `hydrostatic_2d_triangle_layered_round` | 5,633 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_circle_sharp | `hydrostatic_2d_circle_layered_sharp` | 5,762 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_circle_round | `hydrostatic_2d_circle_layered_round` | 5,766 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_box_cylinder_sharp | `hydrostatic_2d_box_cylinder_layered_sharp` | 10,434 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_box_cylinder_round | `hydrostatic_2d_box_cylinder_layered_round` | 10,413 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_couette_r10_sharp | `taylor_couette_2d_r10_layered_sharp` | 7,402 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_couette_r10_round | `taylor_couette_2d_r10_layered_round` | 7,406 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_couette_r20_sharp | `taylor_couette_2d_r20_layered_sharp` | 14,688 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_couette_r20_round | `taylor_couette_2d_r20_layered_round` | 14,689 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n50_3d_sharp | `cavity3d_n50_rot30_walls_layered_sharp` | 77,287 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n50_3d_round | `cavity3d_n50_rot30_walls_layered_round` | 77,961 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n70_3d_sharp | `cavity3d_n70_rot30_walls_layered_sharp` | **没有**（没有冻结状态：取状态的运行崩了）| | | | |
| p2_n70_3d_round | `cavity3d_n70_rot30_walls_layered_round` | 162,295 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n100_3d_sharp | `cavity3d_n100_rot30_walls_layered_sharp` | 347,782 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_n100_3d_round | `cavity3d_n100_rot30_walls_layered_round` | 345,447 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_couette_3d_sharp | `taylor_couette_3d_layered_sharp` | 76,340 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_couette_3d_round | `taylor_couette_3d_layered_round` | 76,385 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_free_surface_crossing | `free_surface_box_crossing` | 2,452 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |
| p2_free_surface_half_spaces | `free_surface_box_half_spaces` | 2,456 | 0, 0, 0 | 0, 0, 0 | 逐位相同、逐位相同 | 逐位相同 |

共 32 个：31 个全对，0 个有漏掉的行或不一致，1 个没有表。冻结状态：`box_run.py` 到 t ≈ 1（N = 100 到 0.24），1 号卡；加载（生成和松弛）也在 1 号卡。检查同第一期第六至九轮。`free_surface_box_simple` 没有 crossing 的墙，不做。
