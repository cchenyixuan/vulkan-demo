| 编译 | 函数 | 指令数 | OpSelect | 条件分支：条件是特化常量 | 条件分支：条件由数据算出 | OpSwitch | 循环 |
|---|---|---|---|---|---|---|---|
| 不优化（-O0，函数保留） | `main` | 164 | 1 | 0 | 1 | 0 | 0 |
| 不优化（-O0，函数保留） | `wall_crossing_sample_fluid_sigma_corrected` | 123 | 1 | 1 | 0 | 0 | 0 |
| 不优化（-O0，函数保留） | `wall_crossing_plane_normal` | 61 | 2 | 0 | 0 | 0 | 0 |
| 不优化（-O0，函数保留） | `wall_crossing_mesh_planes_pair_geometry` | 418 | 12 | 1 | 2 | 0 | 0 |
| 求解器的参数（-O，全部内联进 main） | `the whole module` | 354 | 26 | 9 | 3 | 1 | 0 |

`_test_wall_mesh_planes.comp`（它只调用求解器的两个函数）的 SPIR-V，`spirv-dis` 反汇编后数的。`wall_crossing_mesh_planes_pair_geometry` 里由数据决定的两个条件分支都在调试用的粒子对计数块里（`if (WALL_CROSSING_COUNT_PAIRS)`，特化常量 122，运行时为 0，整块不执行）；计数块之外这个函数没有条件分支。`main` 的那一个是测试着色器自己的越界判断。
