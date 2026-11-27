| 算例 | 默认（145 = 0） | 计数打开（`V7_WALL_CROSSING_PAIR_COUNTERS=1`） | 计数代码整段删掉（临时工作树，ca653b2） |
|---|---|---|---|
| 2-D 250² 盒子写成半空间 | 56 / 48 / 40 / 56 | 56 / 48 / 40 / 56 | 56 / 48 / 40 / 56 |
| 2-D 250² 只转墙 | 56 / 48 / 40 / 56 | 56 / 48 / 40 / 56 | 56 / 48 / 40 / 56 |
| 2-D Taylor–Couette R1/h = 20 | 56 / 56 / 40 / 56 | 56 / 56 / 40 / 56 | 56 / 56 / 40 / 56 |
| 3-D N = 50 转 30° | 78 / 56 / 64 / 64 | 78 / **64** / 64 / 64 | 78 / 56 / 64 / 64 |
| 3-D N = 100 盒子写成半空间 | 78 / 56 / 64 / 64 | — | 78 / 56 / 64 / 64 |

寄存器：近壁融合遍 / 近壁受力 / 内部融合遍 / 内部受力（VK_KHR_pipeline_executable_properties，不派发）。
数据：`logs/general_geometry/round4/registers/`（默认）、`registers/counters_on_*.json`（打开）、`registers_without_counter_code.out`（删掉）。
