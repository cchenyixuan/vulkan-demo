| 壁面 | 运行 | 在哪跑 | 到 t | 粒子 | \|v\| 最大 / √(gH)（t = 8–10） | \|v\| 均方根 / √(gH) | 压力水平 / ρgH | 压力误差均方根 / ρgH（去掉水平） | 离墙最小 / Δx | 回退（梯度 / 修正） |
|---|---|---|---|---|---|---|---|---|---|---|
| 规则 6：`layered` + `round` + `poisson` + 按层松弛 + `flush` + 松弛（`hydrostatic_3d_hexagonal_prism_default`） | `prism_rule6_local_r1` | 本机 1 号卡 | 10.08 | 40,375 / 40,375 | 2.55e-02 | 1.66e-03 | -0.105 | 1.21e-03 | +0.272 | 0 / 0 |
| 规则 6：`layered` + `round` + `poisson` + 按层松弛 + `flush` + 松弛（`hydrostatic_3d_hexagonal_prism_default`） | `prism_rule6_local_r2b` | 本机 1 号卡 | 10.08 | 40,375 / 40,375 | 2.63e-02 | 1.61e-03 | -0.101 | 1.23e-03 | +0.272 | 0 / 0 |
| 规则 6：`layered` + `round` + `poisson` + 按层松弛 + `flush` + 松弛（`hydrostatic_3d_hexagonal_prism_default`） | `prism_rule6_r1` | 远端 | 10.08 | 40,375 / 40,375 | 2.94e-02 | 1.86e-03 | -0.048 | 1.43e-03 | +0.272 | 0 / 0 |
| 规则 6：`layered` + `round` + `poisson` + 按层松弛 + `flush` + 松弛（`hydrostatic_3d_hexagonal_prism_default`） | `prism_rule6_r2` | 远端 | 10.08 | 40,375 / 40,375 | 2.85e-02 | 1.78e-03 | -0.075 | 1.30e-03 | +0.272 | 0 / 0 |
| 点阵 + `standoff`，不松弛（`hydrostatic_3d_hexagonal_prism`，对照） | `prism_lattice_r1` | 远端 | **崩**（最后一次体积约束记录 t = 0.60，下一次采样时 `hydrostatic.py` 的压力拟合报 SVD 不收敛，应是状态已非有限，没写 summary） | — | — | — | — | — | — | — |
| 点阵 + `standoff`，不松弛（`hydrostatic_3d_hexagonal_prism`，对照） | `prism_lattice_local` | 本机 1 号卡 | **0.72 时失败** | **54 / 39,175** | — | — | — | — | -0.035 | 55,543 / 59,476 |
| 规则 2 的壁面：`fitted` + 补洞 + `flush` + 松弛（`hydrostatic_3d_hexagonal_prism_fitted_flush_relax`，加跑） | `prism_fitted_r1` | 本机 1 号卡 | 10.08 | 40,375 / 40,375 | 3.73e-02 | 1.47e-03 | -0.260 | 7.80e-04 | +0.275 | 0 / 0 |
| 规则 2 的壁面：`fitted` + 补洞 + `flush` + 松弛（`hydrostatic_3d_hexagonal_prism_fitted_flush_relax`，加跑） | `prism_fitted_r2` | 本机 1 号卡 | 10.08 | 40,375 / 40,375 | 3.48e-02 | 1.43e-03 | -0.269 | 7.46e-04 | +0.275 | 0 / 0 |

到 t = 10（`hydrostatic.py run --time 10`），量的定义同论文核对 3.3（末 1/5 段，单位 √(gH)，H = 流体的外包盒沿重力方向的范围）。
规则 6：4 / 4 次不丢粒子。
规则 6 ÷ 点阵：没有可比的运行（点阵没有一次跑完不丢粒子）。
规则 6 ÷ 规则 2 的 `fitted`（中位数）：均方根 1.19，最大 0.76。
