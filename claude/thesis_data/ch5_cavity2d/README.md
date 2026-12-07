# 二维顶盖驱动方腔（Re = 1000）：论文 5.5.2 新图的数据（交叉壁面）

由 `experiment/wall_crossing/ch5_cavity2d.py` 生成（`run` 跑、`process` 把快照化成插值结果、`export` 导出一次运行、`finish` 出总表）；报告 `claude/cavity2d_thesis_data_report.md`。

## 来源

论文表 5.4 的四次交叉壁面运行（`n250_reflection_full_volume`、`n500_reflection_full_volume`、`n1000_complete_volume`、壁面存储报告第 11.5 节的 `r5_n500`）都已经没有 80–100 s 窗口内的快照，只剩 28 点和中线的在线采样，算不出速度场（报告第 1 节）。所以这里的数据**全部来自用最终实现重跑的三次**：

| 运行 | 分辨率 | 卡 | 平均窗口（s） | 快照（= 样本） |
|---|---|---|---|---|
| `n250` | 250²（Δx = 0.004 m） | 0（fb83f0da…） | 80.10–100.08 | 112 |
| `n500` | 500²（Δx = 0.002 m） | 0（fb83f0da…） | 80.64–100.62 | 112 |
| `n1000` | 1000²（Δx = 0.001 m） | 1（ae137c66…） | 80.64–100.62 | 112 |

- **构建**：分支 `v7-crossing-geometry-p2`，与 th554 同一构建：从冻结检出 `vulkan-demo-wall-crossing-th554run`（提交 8fc99303，干净）起跑，日志写在开发树的 `logs/ch5_cavity2d/`（本机，不入库）。单卡（K = 1），没有开任何实验开关。
- **算例**：`cases/lid_driven_cavity_2d_n{250,500,1000}_xi0p001_eps0p0025_crossing_constraint_off`，即默认的 crossing 算例去掉 `numerics.volume_constraint` 那一段（加载器的默认是关）；其余设置都不变：ν = 1.0e-3 m²/s（`stick_water`），U = 1 m/s，h = 5Δx（核的支撑半径），c0 = 100 m/s，CFL 0.15，ξ = 0.001，ε² = 0.0025h²，PST 开（0.1 / 0.0005），δ = 0.1，几何文件是 `cases/lid_driven_cavity_2d_n*/` 的 OBJ（与表 5.4 的运行相同）。
- **协议**：从静止起跑；每 0.18 s 一个样本（250² / 500² / 1000²：6 000 / 12 000 / 24 000 步），t ≥ 80.08 起每个样本步也存一次快照；在 max(100.08, t_定常 + 20) 停（100.08 = 556 × 0.18，保证窗口里的每个样本都有快照）。平均窗口 = 最后 20 s 的样本（分析工具的规则，(t_last − 20, t_last]）。定常判据：相邻两个窗口（56 个样本 = 10.08 s）的平均剖面（56 个 Marchi 点）和平均动能的相对变化都 < 1e-3。500² 和 1000² 都在 t = 80.64 才过（250² 在 70.56），所以它们停在 100.64，窗口 80.64–100.62。

结果一览（mid；括号里是对 Marchi 等 2021 的偏差，负 = 比参考弱；详见 `extrema.json` 和报告）：

| 运行 | ψ_min | u_min | v_max | v_min | 28 点 L2（u / v） |
|---|---|---|---|---|---|
| `n250` | −0.11776（−0.99 %） | −0.38571（−0.74 %） | 0.37398（−0.79 %） | −0.52318（−0.74 %） | 0.0034 / 0.0035 |
| `n500` | −0.11826（−0.57 %） | −0.38731（−0.32 %） | 0.37585（−0.29 %） | −0.52562（−0.28 %） | 0.0029 / 0.0027 |
| `n1000` | −0.11858（−0.30 %） | −0.38834（−0.06 %） | 0.37686（−0.02 %） | −0.52688（−0.04 %） | 0.0026 / 0.0026 |

## 坐标系（全部用 mid）

壁面在盒面上，即最外层流体粒子之外半个间距。L = 盒面间距 = 1 + Δx（m）。原点在左下盒面角，x/L、y/L ∈ [0, 1]，顶盖在 y/L = 1，向 +x 运动。速度除以 U，ψ 除以 UL。与分析工具（`experiment/wall_crossing/cavity_tables.py`）的 mid 帧相同。求解器坐标 x_s 与它的关系：x/L = (x_s + L/2)/L。

## 插值

与分析工具算流函数时相同（`experiment/validation/cavity_sampling.interpolate`）：线性基 [1, Δx/h, Δy/h] 的 MLS，Wendland C4 权、支撑半径 h，权 w_j = W(|p − x_j|/h) V_j，V_j = m_j/ρ_j；用快照里的全部粒子（流体加壁面存储的各行，壁面粒子不动，速度为 0，顶盖为 U）。矩阵条件数 ≥ 1e8 或邻居少于 6 个时退回 Shepard（本数据里一次也没有发生）。先对每个快照插值，再对窗口内的快照取平均（时间平均速度场，不是平均粒子场的插值）。

## 文件

- `fields/<run>.npz`（压缩 npz，float32；`valid` 为 bool）：`x`、`y`：401 个节点坐标（x/L、y/L，[0, 1] 等距，含边界节点）；`u`、`v`、`speed`、`psi`、`valid`：401 × 401，**下标 [j, i] = (y_j, x_i)**（第一维是 y）。`speed` = |时间平均速度|/U。`psi` 从底面盒面（ψ = 0）沿 y 向上对时间平均的 u 做梯形积分（Marchi 等 2021 的定义，分析工具的做法）；其余三个盒面上的 ψ 不严格为 0（250² / 500² / 1000² 最大 7.6e-4 / 4.3e-4 / 3.0e-4，来自下面无效节点上的插值；分析工具自己的 ψ 在顶盖那一行是 2.1e-3 / 1.1e-3 / 5.6e-4）。`valid = False`：离最近的盒面不到半个间距（即外圈那一圈边界节点，每个场 1 600 个），这些节点上的值是插值，但混进了壁面粒子，不可靠。
- `profiles/<run>_u_at_x_half.csv`、`profiles/<run>_v_at_y_half.csv`：两条中线 u(x/L = 1/2, y/L) 和 v(x/L, y/L = 1/2)，各 1 001 个等距点（position = 0, 0.001, …, 1），列 `position`、`value`、`valid`。只采到最外层流体粒子为止：离盒面不到半个间距的点 `valid = 0`、`value` 为空，不外推。盒面上的值（顶盖 u = 1，其余为 0）单独在 `profiles/box_face_values.csv`。
- `points28/<run>.csv`：Marchi 等（2021）的 28 + 28 个点（mid 帧的位置），Marchi 值，SPH 值（这些点上的时间平均 MLS，与场同一种插值、同一批快照），误差 = SPH − Marchi，SPH 值的标准误。
- `extrema.json`：每次运行的 u_min、v_max、v_min（值、位置、标准误、对 Marchi 的偏差 %）与 ψ_min（值、(x, y)、各自的标准误、偏差 %），全部 mid。u_min、v_max、v_min 取时间平均剖面（1 001 点）离散极值附近 7 个点的抛物线顶点；ψ_min 取 401² 场上 ψ 的格点最小值附近 5 × 5 节点的二次曲面极值，在 |x_s|、|y_s| < 0.3 m 里找（分析工具的范围）。标准误 = std·√(τ_int/n)，τ_int 是积分自相关时间，值和位置都按快照逐个取。偏差 % = 100(|值|/|Marchi| − 1)，负 = 比 Marchi 弱。
- `runs.csv`：三次重跑（`used_for_data = 1`）和表 5.4 的四次旧运行（`0`）：运行记录、提交、实现（第一版 / 最终）、体积约束、窗口、样本数、窗口内的快照、进入稳态的时间（运行器的判据 / 滑动窗口重算）、用时、φ_min/Δx、出盒计数、是否失败。
- `analysis/ch5_<run>.json`：分析工具 `experiment/wall_crossing/cavity_tables.py` 的旧格式（极值、ψ_min 的三个坐标系、28 点在 wall / mid 两个坐标系下的误差、诊断量、历史）。其中 ψ_min 用的 513² 格点 u 是从快照的插值缓存里读的（1000² 和 500² 的快照算完就删了：C 盘只剩约 2 GB）；在快照还在的 250² 上，它与分析工具直接读快照算的结果逐位相同。

## 复现

```bash
# 冻结检出里起跑（脚本按路径启动，`experiment` 指向冻结检出）
cd ../vulkan-demo-wall-crossing-th554run
WALL_CROSSING_LOG_ROOT=<开发树>/logs/ch5_cavity2d <python> <开发树>/experiment/wall_crossing/ch5_cavity2d.py run \
    --tree . --resolution 1000 --device 1 --uuid ae137c668a40f5acaab90a83f7cda175
# 开发树里：快照化成插值结果（--follow 随运行走，--delete 化完就删快照）、导出、总表
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cavity2d process --run ch5_n1000 --follow --delete
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cavity2d export --run ch5_n1000
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cavity2d finish
```
