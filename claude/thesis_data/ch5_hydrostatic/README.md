# 论文 5.5.1 静水盒的数据（th551）

由 `experiment/wall_crossing/th551_hydrostatic.py` 生成；报告 `claude/hydrostatic_th551_report_20261205.md`。每个数都能从 `runs.csv` 的 `run_id` 追到运行记录（开发树 `logs/wall_crossing/runs.jsonl`，本机，不入库）和运行目录（`logs/wall_crossing/hydrostatic/<name>/`）。

## 构建与机器

- 分支 `v7-crossing-geometry-p2`。求解器与 7ad5b596 相同（只加了 experiment/ 下的工具）；运行时的工具提交见 `runs.csv` 的 `commit` 列（crossing 的 r01–r03、r13–r15 是 d5b2c736，其余 crossing 和全部 adami 是 b4eaa486；两者之间只改了工具的失败规则（见报告 A.2），求解器、着色器、算例相同）。crossing 与 adami 是同一构建。
- 机器 DESKTOP-LDQTHT7（本机）；GPU 两张 NVIDIA GeForce RTX 5090，驱动 576.88（uuid fb83f0da…：接显示器的那张；ae137c66…：不接显示器的那张）（每次运行用哪张卡见 `runs.csv` 的 `device_uuid` 与 `gpu`）。两张卡各跑一半，组间交替排。
- 每次运行独占一张卡；`wall_clock_seconds` 是整个进程的用时（含启动），`steps_per_second` 是求解器主循环的步速。

## 算例

| 组 | 算例文件 | 壁面 |
|---|---|---|
| (i) crossing | `cases/wall_crossing/hydrostatic_2d_n250_g30_crossing/case.yaml` | 穿越分数壁（壁面独立存储，盒子路径），总体积约束打开 |
| (ii) adami | `cases/wall_crossing/hydrostatic_2d_n250_g30_adami/case.yaml` | Adami、Hu、Adams（2012）壁面：11 层壁粒子，壁面密度固定为 ρ0，壁面压力由流体压力外推（含体力项），无滑移用虚速度 |

两个算例只差 `wall_boundary` 一行（crossing 另有体积约束和 `wall_crossing.continuity: extrapolate`）。粒子文件 `cases/lid_driven_cavity_2d_n250/{domain,wall,wall_top,frame}.obj`（方腔的几何，盖子换成静止壁）。

## 常数

| 量 | 值 |
|---|---|
| ρ0 | 1000 kg/m³ |
| ν（运动粘度） | 1.0e−3 m²/s |
| c0 | 100 m/s |
| 状态方程 | p = B[(ρ/ρ0)^γ − 1]，B = ρ0 c0²/γ = 1.428571e6 Pa，γ = 7，**没有背景压力**（`experiment/v7/shaders/helpers.glsl` 的 `tait_pressure`） |
| 重力 g | (−5, −8.660254038) m/s²，\|g\| = 10，偏离 −y 30° |
| Δx（粒子间距） | 0.004 m |
| h（核的支撑半径） | 0.02 m（h/Δx = 5） |
| Δt | cfl · h / c0 = 0.15 × 0.02 / 100 = 3.0e−5 s |
| 步数 | 334 000（t_end = 10.02 s：10 s 向上取到 defrag 周期 1000 步的整数倍） |
| 采样间隔 | 2000 步 = 0.06 s（工具的默认值 0.05 s，取到 defrag 周期的整数倍） |
| 密度扩散 δ | 0.1 |
| 粒子位移（PST） | 主项 0.1，反聚集项 0.0005 |
| 核梯度修正 | 打开，正则化 ξ = 0.001 |
| 粘性、扩散分母里的 ε² | 0.0025 h² |
| 初始条件 | 251 × 251 = 63 001 个流体粒子在 [−0.5, 0.5]² 的方格点阵上，密度均匀为 ρ0，速度为零，压力为零 |
| 盒（壁面平面） | x, y ∈ [−0.502, 0.502]（流体包围盒向外扩一个粒子半径；两组相同） |
| 边长 H_s | 1.004 m |
| 沿重力方向的伸展 H_g | Σ_k \|ĝ_k\| H_s = (0.5 + 0.8660) × 1.004 = 1.37149 m |
| √(g H_s) / √(g H_g) | 3.16860 / 3.70336 m/s |
| ρ0 g H_s / ρ0 g H_g | 10 040 / 13 714.9 Pa |
| crossing 的总体积约束 | 弛豫时间 τ = 1 s，每 6000 步（0.18 s）更新一次，度量为平均每粒子体积（GPU 求和），积分项 T_I = 4τ；它对每个流体粒子加同一个相对密度变化率，只移动压力电平，不产生压力梯度 |
| adami 的壁粒子 | 8 767 + 2 761 = 11 528 个，在粒子池里 |
| crossing 的壁面存储 | 11 528 个壁粒子中离盒面在 h 以内的 5 100 个 |

## 量的定义

记全体存活流体粒子为 i，|v_i| 为速度大小，φ_i 为到最近盒面的有符号距离（盒外为负），s_i = ĝ·r_i。

- **速度**：最大速度 max_i |v_i|；均方根速度 √(mean_i |v_i|²)；盒内最大速度只取 φ_i ≥ 0 的粒子。
  - 5–10 s：5 ≤ t ≤ t_end 各采样的平均（最大速度与均方根速度各自平均）；
  - 8–10 s（论文容器表的定义）：8 ≤ t ≤ t_end 各采样中最大速度的最大值，与均方根速度的平均；
  - t_end：最后一个采样（t = 10.02 s）。
- **压力**：参考解为求解器状态方程的精确静水解，
  (ρ_ref/ρ0)^(γ−1) = 1 + (γ−1) |g| (s − s0) / c0²，p_ref = B[(ρ_ref/ρ0)^γ − 1]，
  s0 由 Σ_i m_i/ρ_ref(r_i) = Σ_i m_i/ρ0（现存粒子的初始体积；初态密度均匀为 ρ0）定出（牛顿迭代，float64）。
  误差 e_i = p_i − p_ref,i，电平 ē = mean_i e_i，**去电平误差** e_i − ē：均方根、最大绝对值，以及按 φ_i/Δx 分层 [0,1)、[1,2)、[2,3)、[3,5)、≥ 5 的均方根（φ < 0 的粒子算进第一层）。
  线性参考 p_lin,i = ρ0 g·(r_i − r_c)（r_c 为盒心；`hydrostatic.py` 的做法），同样去电平；“两种参考之差”是两个去电平误差逐粒子之差的均方根与最大绝对值。
- **穿壁**：整次运行中 φ_min/Δx；曾在盒外（φ < 0）的粒子数（按粒子编号累计：初始上传时把每个粒子在算例里的行号写进 `extension_fields`，没有核读它，defrag 随粒子搬运，同 `experiment/seam_audit/canonical_dump.py`）；丢失的粒子数（离开网格而被删除）与首次丢失的时刻；失败（运行停止：速度出现非有限值，或丢失超过 1 % 的流体）。
- **最快粒子**：每个采样里最快的流体粒子所在的区域：离某个盒面在 b 以内算“靠这面壁”，b = 0.052 m（即 x < −0.45 为“左”，同 `claude/wall_store_report.md` 9.4 的定义）；靠两面壁为角。“重力指向的角”= 左下角（x−y−）。统计 5 ≤ t ≤ t_end 的采样。
- **诊断（不进论文）**：电平 ē；平均密度；流体体积偏差 Σ m_i/ρ_i ÷ Σ m_i/ρ0 − 1。crossing 的体积约束直接作用在这两个量上。

## 文件

| 文件 | 内容 |
|---|---|
| `runs.csv` | 每次运行一行：组、run id、commit、机器、GPU、上面全部的量（原始单位 m/s、Pa）、用时。列名后缀 `_mean_5_end` = 5–10 s 平均，`_mean_8_end` = 8–10 s 平均，`_max_8_end` = 8–10 s 最大值，`_final` = t_end |
| `summary.csv` | 每组一行：没有失败的运行的中位数、四分位（`_q1`、`_q3`）、最小、最大；失败数与时刻；代表运行 |
| `constants.json` | 盒、尺度、算例常数；两组中位数之比 |
| `tables.md` | 报告里的表（由上面三个文件生成：`th551_hydrostatic.py markdown`） |
| `crossing_representative/`、`adami_representative/` | 每组 8–10 s 最大速度最接近中位数的一次：`series.csv`（t、最大速度、均方根速度、盒内最大速度、动能 ½Σ m\|v\|²（J，每单位厚度）、去电平误差的均方根与最大值、φ_min/Δx、盒外粒子数、最快粒子的区域；`diagnostic_` 开头的列是诊断）、`final.npz`（t_end 的位置、速度、密度、压力、p_ref、线性参考、φ、粒子编号）、`run.json` |
| `structure.md`、`structure.png` | 代表运行 t_end 的速度场结构（B2） |
| `voxel_order_200.json` | 体素表对照（报告 A.5）：两组 200 步的 canonical / 默认体素表各两次及其逐位比较，带 run id |
| `campaign.log` | 整轮运行的经过（开始、结束、中断与改规则的说明） |

复现：`python -m experiment.wall_crossing.th551_hydrostatic run --case <算例> --name <名字> --device 1 --time 10`；表：`… tables --set a --group crossing=th551_a_crossing_r --group adami=th551_a_adami_c --out claude/thesis_data/ch5_hydrostatic`，`… markdown --dir claude/thesis_data/ch5_hydrostatic`。

## B 的数据（报告 B 节）

| 目录 | 内容 |
|---|---|
| `long_runs/` | B1：各一次到 t = 100.02 s（`th551_b1_crossing_r01` = wc-20261205-092503-8ee7，`th551_b1_adami_r01` = wc-20261205-092503-9d48，提交 6db2ef42）：整段 `series.csv`（列同 A 的运行目录），`slopes.md` / `slopes.json`（10 ≤ t ≤ 100.02 的最小二乘斜率；`th551_hydrostatic.py slopes`） |
| `budget/` | B2：密度收支（`experiment/wall_crossing/th551_budget.py`，标签 crossing-pool 的构建 9afd2481；adami = wc-20261205-094338-e2d9，crossing（无体积约束的诊断算例）= wc-20261205-100351-85b3）：每个区域每个流体粒子的时间平均密度变化率，5 ≤ t ≤ 8.01（`th551_hydrostatic.py budget-table`） |
| `three_d/` | B3：3-D 48³、重力偏离三个轴（`cases/wall_crossing/hydrostatic_3d_n48_gtilt_{crossing,adami}`），各 6 次到 t = 10.00，提交 6db2ef42；文件同 A（`runs.csv`、`summary.csv`、`constants.json`、`tables.md`、代表运行的 `series.csv` 与 `run.json`；t_end 状态每个 4.4 MB，只留在本机的运行目录）。3-D 常数：Δx = 1/48 m，h = 4Δx，Δt = 1.25e−4 s，每 1000 步（0.125 s）采样；盒 [−0.5, 0.5]³；区域的带宽 b = 0.052/1.004 × 边长 = 0.0518 m，8 个角、12 条棱 |

## C 的数据（报告 C 节，可选部分）

| 文件 | 内容 |
|---|---|
| `resolution.md` | 250² / 500² / 1000² 的对照与 crossing 的表观阶（`th551_hydrostatic.py resolution`） |
| `resolution_500/`、`resolution_1000/` | 文件同 A（`runs.csv`、`summary.csv`、`constants.json`、`tables.md`、crossing 代表运行的 `series.csv`、`run.json`；t_end 状态只留在本机）。算例 `cases/wall_crossing/hydrostatic_2d_n{500,1000}_g30_{crossing,adami}`（`hydrostatic.py make-cases --resolutions 500 1000`），提交 6db2ef42。adami 的运行都在 t ≈ 1.4–2.1 丢掉超过 1 % 的流体而失败 |

