# 静水盒：论文 5.5.1 的定稿数据（th554）

由 `experiment/wall_crossing/th554_hydrostatic.py`（`run` / `queue` 跑，`tables` 出表）生成；报告 `claude/hydrostatic_th554_report_20261206.md`。每个数都能从 `runs.csv` 的 `run_id` 追到运行记录（开发树 `logs/wall_crossing/runs.jsonl`，本机，不入库）和运行目录 `logs/wall_crossing/hydrostatic/<name>/`（`summary.json`、`series.csv`（全部列）、`entries.csv`、`final.npz`，本机）。

## 构建与机器

- 分支 `v7-crossing-geometry-p2`，求解器与 th553 相同（提交 eb55b54a 起没有改动；默认路径与 th552 / th553 逐位相同，th553 的 canonical 对照）。运行从冻结的检出 `vulkan-demo-wall-crossing-th554run`（工具提交 8fc99303）起，日志写进开发树。没有开任何诊断开关（`switches` 为空）。
- 机器 DESKTOP-LDQTHT7；两张 NVIDIA GeForce RTX 5090，驱动 576.88（uuid fb83f0da…：卡 0，接显示器；ae137c66…：卡 1）。每张卡同时跑两到四个运行（`campaign.log`，中途为平衡两张卡挪过三次队列），用时不可比（250² 一次 42–59 分钟，500² 129 分钟）；结果不受影响。

## 算例与组

| 组 | 算例 | 壁面 | 体积约束 | 运行 |
|---|---|---|---|---|
| `crossing` | `cases/wall_crossing/hydrostatic_2d_n250_g30_crossing_constraint_off` | crossing（静态壁面存储，`continuity: extrapolate`） | 关 | `th554_n250_crossing_r01`–`r12` |
| `crossing_500` | `cases/wall_crossing/hydrostatic_2d_n500_g30_crossing_constraint_off` | crossing | 关 | `th554_n500_crossing_r01` |

只有 crossing，只和精确静水解比（任务书的更正）。开头按原计划起跑的 3 次 adami（`th554_n250_adami_r01`、`r04`、`r08`）在更正后停掉了，没有结果文件，不用。

两个分辨率的几何都是方腔算例 `cases/lid_driven_cavity_2d_n{250,500}` 的粒子文件（盖子静止，当作壁），重力 g = (−5, −8.660254, 0) m/s²（|g| = 10，偏离 −y 30°，指向左下角）。

## 常数

| | 250² | 500² |
|---|---|---|
| 流体粒子 | 63 001 | 251 001 |
| Δx（粒子间距） | 0.004 m | 0.002 m |
| h（核的支撑半径，`smoothing_length`） | 0.02 m = 5Δx | 0.01 m = 5Δx |
| Δt | 3e−5 s | 1.5e−5 s |
| 采样间隔 | 0.06 s | 0.045 s |
| 出盒检查（每 N 步排空一次，读回全部流体位置） | 每 500 步（0.015 s） | 每 500 步（0.0075 s） |
| 盒面（流体的初始包围盒外扩半个间距） | [−0.502, 0.502]² m | [−0.501, 0.501]² m |

两个分辨率共同：ρ0 = 1000 kg/m³，c0 = 100 m/s，Tait γ = 7，B = ρ0c0²/γ = 1.428571e6 Pa，CFL 0.15，δ = 0.1，粘度 ν = 0.001 m²/s（材料 `stick_water` 的 `viscosity`，`constants.json`），PST 开，KCG 修正开；运行到 t = 100 s（250²：3 334 000 步，末态 t = 100.02 s；500²：6 667 000 步，t = 100.005 s），统计窗口 (90, 100] s。

尺度（`constants.json` 的 `scales`）：H_s = 盒的边长（250²：1.004 m，500²：1.002 m）；H_g = Σ_k |ĝ_k| (upper − lower)_k = 盒沿重力方向的伸展（250²：1.37149 m，500²：1.36876 m）；√(gH_s)、√(gH_g)（m/s）、ρ0gH_s、ρ0gH_g（Pa）。

## 量的定义（每个采样，对存活的流体粒子）

- φ_i = 粒子到最近盒面的有符号距离（盒内为正）。**盒内** = φ_i ≥ 0。
- **参考解（自身体积）**：s_i = x_i · ĝ（沿重力方向的坐标），ρ_ref(s) = ρ0 [1 + (γ − 1) g (s − s0) / c0²]^(1/(γ−1))，p_ref(s) = B [(ρ_ref/ρ0)^γ − 1]，s0 由 Σ_i m_i / ρ_ref(s_i) = V 用牛顿法定，V = Σ_i m_i / ρ_i 是这个采样时全部流体粒子的体积（ρ_i 是 GPU 存的密度）。
- **去电平压力误差**：e_i = p_i − p_ref(s_i)（p_i 是 GPU 存的压力）；对盒内粒子取电平 L = mean(e_i)，e′_i = e_i − L。均方根 = √mean(e′²)，最大绝对值 = max|e′|；分层：按 φ_i/Δx 落在 [0,1)、[1,2)、[2,3)、[3,5)、[5,∞) 的盒内粒子各取 √mean(e′²)。
- **速度**：|v_i|；盒内最大速度 = max over 盒内 |v_i|；均方根速度（盒内）= √mean over 盒内 |v_i|²。
- **最快粒子的区域**：盒内最快的那个粒子在哪：角（离左面、底面都 < h；重力指向的角）、底壁（只离底面 < h）、左壁（只离左面 < h）、右壁或顶壁（离右面或顶面 < h，不属于前三者）、内部（离四面都 ≥ h）。
- **诊断（不进论文）**：电平 = mean over 全体流体 (p_i − p_ref,0(s_i))，p_ref,0 是体积 V0 = Σ m_i/ρ0 的参考解（th552 / th553 的定义）；总体积偏差 = V / V0 − 1；去电平压力误差均方根对 p_ref,0（`*_initial_volume`）；全体流体（含盒外）的最大速度与均方根速度。

**窗口值**（`summary.json` / `runs.csv` 的 `*_window_mean`）：窗口 (90, 100] s 内各采样的平均（250² 167 个采样，500² 223 个；t = 90 那个采样不算在内）；`speed_maximum_inside_window_max` = 窗口内盒内最大速度的最大；最快粒子区域的比例 = 窗口内各采样中最快粒子落在该区域的比例。

**位移**：t = 90 s 的采样与末态（t = 100.02 / 100.005 s）之间，两次都在盒内的粒子（按编号对齐）的位移 |x_i(end) − x_i(90)|，以 Δx 计，取均方根与最大。

**每个粒子的窗口平均速度**（`final.npz` 的 `window_mean_speed`）：粒子 i 在窗口内各采样的 |v_i| 的平均（`window_samples` 是它被采到的次数；窗口里丢失的粒子少于全部采样数）。

**整次运行**：φ_min/Δx = 全部采样里 φ 的最小值 ÷ Δx；曾在盒外 = 出盒检查（每 500 步）里 φ < 0 过的流体粒子数；丢失 = 初始流体粒子数 − 末态存活数（离开体素网格的粒子被求解器删除）；第一次出盒 / 第一次丢失的时刻按出盒检查的步数（精度 500 步）；出盒位置沿用 th552 1.2 的分类：`corner` = 第一次被看到在盒外时离左、底两面都 < h，否则写它在哪个面的外面（`left`、`bottom`、`right`、`top`）。失败的判据同 th552（流体丢失超过 1 % 或速度非有限），本轮没有运行失败。

## 文件

| 文件 | 内容 |
|---|---|
| `summary.md` | 每组的中位数（最小 … 最大），原始单位；两个尺度下的无量纲中位数；尺度与常数；核对（出盒、丢失、出盒位置） |
| `runs.csv` | 每次运行一行：组、运行名、run id、提交、机器、卡、算例、窗口、上面全部窗口值与整次运行的量（列名同 `summary.json`）、`outside_where`（出盒位置:个数）、诊断、`elapsed_seconds`（GPU 循环的用时）与 `wall_clock_seconds`（整个进程） |
| `constants.json` | 每组的算例与全部常数、尺度、Tait B、中位数运行的名字 |
| `series/<运行名>.csv` | 每次运行的采样序列：`time` (s)、`speed_root_mean_square_inside` (m/s)、`speed_maximum_inside` (m/s)、`pressure_error_root_mean_square`（自身体积参考，盒内，Pa）、`outside`（这个采样时在盒外的流体粒子数） |
| `final/<组>_<运行名>.npz` | 每组“窗口均方根速度（盒内）最接近组中位数”的那一次（250²：12 次是偶数，中位数是中间两次 r06 与 r10 的中点，两者一样近，取了 r10；500² 唯一的一次）的末态：`time`；`positions`、`velocities`（m、m/s，N×3，z = 0）；`densities`、`pressures`；`pressure_reference`（自身体积的 p_ref）、`pressure_reference_initial_volume`（诊断）；`wall_distance`（φ，m）；`ids`（算例里的行号）；`outside`（φ < 0）；`window_mean_speed`（m/s）、`window_samples`。都是 float32 / int32 / bool |
| `check.png` | 检查用的快速图：各次运行的均方根速度与压力误差的时间历程（对数坐标，灰带 = 窗口），250² 中位数运行与 500² 那一次的窗口平均速度场。只用来确认数据，不是论文的图 |
| `campaign.log` | 运行日记（`logs/wall_crossing/th554_master.log` 的副本） |
