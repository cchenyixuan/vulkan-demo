# 静水盒：adami 穿壁彻查与定常统计的数据（th552）

由 `experiment/wall_crossing/th552_hydrostatic.py` 生成；报告 `claude/hydrostatic_th552_report_20261205.md`。每个数都能从各表的 `run_id` 追到运行记录（开发树 `logs/wall_crossing/runs.jsonl`，本机，不入库）和运行目录（`logs/wall_crossing/hydrostatic/<name>/`、`logs/wall_crossing/th552_track/<name>/`、`logs/wall_crossing/th552_watch/<name>/`）。量的定义、常数与 th551 相同的部分见 `claude/thesis_data/ch5_hydrostatic/README.md`，这里只写新增和不同的。

## 构建与机器

- 分支 `v7-crossing-geometry-p2`。求解器：th551 的构建（7ad5b596 起没有改动）加上提交 5a85021d 的两个诊断开关（默认关闭，默认路径逐位不变，见报告 1.6a）。运行时的工具提交见各表的 `commit` 列（e5cb616a、d21fdda6、f8c7cb0c、f5d2161c … 之间只改了 experiment/ 下的工具：读回方式、新命令；求解器与着色器相同）。
- 运行从冻结的检出 `vulkan-demo-wall-crossing-th552run` 起，日志写进开发树。
- 机器 DESKTOP-LDQTHT7；两张 NVIDIA GeForce RTX 5090，驱动 576.88（uuid fb83f0da…：接显示器的那张；ae137c66…：不接显示器的那张）。第一部分有一段时间卡 0 上两条队列并行（进壁统计与 D 变体的 250²，见 `campaign.log`）：结果不受影响，那段的用时不可比。

## 第一部分（彻查）的文件：`leak/`

算例：`cases/wall_crossing/hydrostatic_2d_n{250,500}_g30_adami`（默认 adami：壁粒子 11 层、存 ρ0）；D4 `hydrostatic_2d_n250_gy_adami`、`hydrostatic_2d_n500_gy_adami`（重力 (0, −10)）；D5 `hydrostatic_2d_n{250,500}_g30_adami_nopst`、对照 `hydrostatic_2d_n250_g30_crossing_nopst`（`numerics.use_pst: false`）。D1 = 环境变量 `V7_ADAMI_WALL_DENSITY=eos`，D2 = `V7_ADAMI_WALL_DIFFUSION=0`（提交 5a85021d），D3 = `th552_hydrostatic.py run --initial tait`。常数同 th551（250²：Δx = 0.004 m，h = 0.02 m，Δt = 3e−5 s，采样 0.06 s；500²：Δx = 0.002 m，h = 0.01 m，Δt = 1.5e−5 s，采样 0.045 s）。

| 文件 | 内容 |
|---|---|
| `entries.md`、`entries_all.csv` | 第 2 项与 D 变体：每组每次运行的出盒 / 丢失数、出盒的地方、时刻、φ_min、8–10 s 均方根速度、近壁区偏差（`th552_hydrostatic.py entry-table`）；`entries_all.csv` 每个出盒粒子一行：组、运行名、run id、粒子编号（算例的行号）、第一次 φ < 0 的步与时刻（每 20 步检查一次）、位置、φ/Δx、到左面 / 底面的有符号距离 /Δx、速度、在哪（`corner` = 离两面下壁都在 h 以内；否则它后面的那面壁）、离开网格的步与时刻 |
| `track_n250/`、`track_n500/` | 第 3 项的逐步追踪（`th552_hydrostatic.py track`、`track-report`）：`particles.md`（前 5 个出盒粒子的关键时刻表）、`particle_<id>.csv`（每 50 步一行，事件前后 20 步内每步一行；列见下）、`particle_<id>.png`、`near_corner.png`（近角区的流体与壁粒子相对静水解的偏差、盒外 / 曾在盒外 / 删除的粒子数随时间）、`key_moments.json`。全分辨率的记录（每一步、全部候选粒子，250² 约 1.9 GB）只在本机 `logs/wall_crossing/th552_track/<name>/` |
| `checks/` | 默认路径逐位对照：`<组>_<构建>_vs_<构建>.compare`（canonical 体素表 200 步，old = e5cb616a，new = 5a85021d）；D1 的核对脚本与输出（壁粒子存的密度对 ρ0 与对 ρ0 (1 + p_w/B)^(1/γ) 的最大差） |

`particle_<id>.csv` 的列：`time`；`step`、`id`；`x`、`y`（m）；`phi_over_dx`（到最近盒面）、`left_over_dx`、`bottom_over_dx`（到左面、底面的有符号距离，盒外为负）；`vx`、`vy`；`density`、`pressure`（GPU 存的值，读回后加存储偏移，float64）；`pressure_reference`、`density_reference`（该处 Tait 精确静水解，s0 每 50 步由全体流体重算）；`pressure_fluid_*`、`pressure_wall_*`、`viscous_fluid_*`、`viscous_wall_*`（主机按 `force.comp` 重算的加速度分解，m/s²；重力是常量 (−5, −8.660254)）；`acceleration_gpu_*`（GPU 的加速度，含重力）；`shift_gpu_*`（GPU 的 PST 位移，m，这一步读回的是下一步要用的）；`shift_fluid_*`、`shift_wall_*`（主机重算的位移，流体对 / 壁面对）；`fluid_neighbours`、`wall_neighbours`（h 内）；`kernel_sum`；`wall_pressure_minimum/mean/maximum`（壁面邻居的压力）与 `wall_fluid_neighbours_of_minimum/mean/of_maximum`（这些壁粒子 h 内的流体粒子数）；`drift_fluid`、`drift_wall`、`diffusion_fluid`、`diffusion_wall`（主机按 `correction_density.comp` 重算的密度变化率四项，kg/m³/s，用上一步的 ρ_n、这一步的位置、速度和修正矩阵）；`density_rate_gpu`（(ρ_{n+1} − ρ_n)/Δt，GPU 存的密度之差，量化约 2 kg/m³/s（250²）/ 4 kg/m³/s（500²））；`tic_symmetric`（1 = 用 p_i + p_j 那一支）；`displacement_*`（这一步实际的位移）；`velocity_step_*`（vΔt）；`pressure_minus_reference`、`density_minus_reference`；`applied_shift_*`（这一步实际用到的位移 = 上一步读回的 `shift_gpu_*`）；`gravity_*`。

第 8 项（影响面）的新运行只在本机 `logs/wall_crossing/th552_watch/<name>/`（`summary.json`、`entries.csv`、`series.csv`），报告 1.8 列出了 run id 和结论：方腔 adami（`cases/lid_driven_cavity_2d_n{250,500,1000}_xi0p001_eps0p0025_adami`，重跑，`th552_hydrostatic.py watch`）250² 到 t = 100、500² 与 1000² 到 t = 10，每 20 步（1000²：每 100 步）检查一次有无流体粒子在盒外。

## 第二部分（跑到定常）的文件

每一项一个目录（`n250/`（各组 24 次：第 1–12 次与后补的第 13–24 次，同一冻结检出）、`n500/`（各 3 次）、`n1000/`（各 1 次）、`d3/`（各 3 次）），由 `th552_hydrostatic.py steady-tables` 和 `steady-markdown` 生成。三组：`crossing`（默认）、`adami`（默认，壁粒子存 ρ0）、`adami_eos`（`V7_ADAMI_WALL_DENSITY=eos`，第一部分的 D1，对照）。运行名 `th552_p2_<项>_<组>_rNN`，运行目录 `logs/wall_crossing/hydrostatic/<name>/`（`summary.json`、`series.csv`，本机）。

判据（在线判，`queue --steady`）：从 t = 30 s 起，在每个 10 s 边界之后的第一个采样处看最近三个 10 s 窗口 (10k, 10(k+1)]：均方根速度（全体流体）的窗口平均之最大 / 最小 ≤ 1.10，去电平压力误差均方根（全体流体）≤ 1.05；对最近 30 s 的采样作最小二乘直线，|斜率 × 30 s ÷ 平均| 对均方根速度 ≤ 10 %、对压力误差 ≤ 5 %。满足就停，T_s = 那个边界；上限 t = 200 s，到上限仍不满足标“未定常”，取最后 30 s。`steady-tables` 从采样序列按同一判据离线重算每次运行的 T_s（`steady_time`；在线的值在 `steady_time_online`，只有 250² 的 crossing r01、adami r01 两次不同，见报告 2.0）。统计窗口 = (T_s − 30 s, T_s]。

| 文件 | 内容 |
|---|---|
| `runs.csv` | 每次运行一行（列见下） |
| `summary.csv` | 每组一行：运行数、失败数与时刻、定常 / 未定常数、有粒子在盒外 / 有丢失的运行数、提交、机器、开关；`runs.csv` 每个数值列的 `_median`、`_q1`、`_q3`、`_minimum`、`_maximum`（只用没有失败的运行） |
| `constants.json` | 每组的算例、常数（Δx、h、Δt、采样间隔、c0、γ、ν、δ、体积约束设置、PST、重力、盒面、H_s、H_g、粒子数）与尺度 √(gH_s)、√(gH_g)、ρ0gH_s、ρ0gH_g；组间中位数之比（`median_ratio`，对第一组）；判据的阈值 |
| `tables.md` | 常数表与汇总表：每个量的中位数（四分位；最小 … 最大）和按两个尺度的无量纲值，组间中位数之比 |
| `resolution/resolution.md` | 2-D 三个分辨率（250²、500²、1000²）的分辨率表（`steady-resolution`，读 `n250/`、`n500/`、`n1000/` 的 `runs.csv`）：每组每个分辨率的运行 / 失败 / 定常数、T_s、盒内最大速度、均方根速度、去电平压力误差（窗口值的中位数），以及表观阶 log₂(e_粗 / e_细)；只有 crossing 在三个分辨率都有定常值 |

`runs.csv` 的列：`set`、`group`、`run_id`、`name`、`commit`、`machine`、`device_uuid`、`gpu`、`switches`；`failed`、`failed_time`、`end_time`；`steady`、`steady_time`（离线重算）、`steady_time_online`；`wall_clock_seconds`、`steps_per_second`；`window_start`、`window_end`、`window_samples`；`*_window_mean`（统计窗口内各采样的平均）：`speed_maximum`、`speed_maximum_inside`（m/s；盒内 = φ ≥ 0）、`speed_root_mean_square`、`speed_root_mean_square_inside`、`pressure_error_root_mean_square`、`pressure_error_maximum`、`pressure_error_root_mean_square_inside`、`pressure_error_maximum_inside`（Pa，去电平：减去该时刻对精确静水解的最小二乘电平）、`pressure_error_root_mean_square_layer_{0_1,1_2,2_3,3_5,5_inf}`（离最近盒面 [0,1)、[1,2)、[2,3)、[3,5)、≥5 Δx 的流体）、`near_corner_density_deviation`、`near_{corner,bottom,left}_pressure_deviation_level_free`（近角区 / 底壁区 / 左壁区的 p − p_ref − 电平的平均，区的定义同 `leak/`）；`speed_maximum_window_max`、`speed_maximum_inside_window_max`（窗口内的最大）；`final_ratio_speed`、`final_ratio_pressure`、`final_relative_change_speed`、`final_relative_change_pressure`（判据在 T_s（未定常时：最后一个边界）的四个值）；`speed_maximum_max_8_10`、`speed_maximum_inside_max_8_10`、`speed_root_mean_square_mean_8_10`、`pressure_error_root_mean_square_mean_8_10`（同一运行 8–10 s 的值，th551 的定义）；`wall_distance_minimum_over_spacing`（整次运行的 φ_min/Δx）、`ever_outside`、`outside_final`、`fluid_lost`、`first_loss_time`（第二部分没有开每 20 步的出盒检查，`first_outside_time` 为空、`entries_corner`、`entries_other` 为 0；出盒只在采样时刻数）；`fastest_in_lower_corner_fraction`（窗口内各采样中最快的流体粒子在重力指向之角（离两面下壁都在 h 以内）的比例）、`fastest_regions_window`；`diagnostic_pressure_level_final`（末态的压力电平，Pa）、`diagnostic_density_mean_final`、`diagnostic_volume_deviation_final`（Σ m/ρ 对初值的相对偏差）。

各项的常数：250²：Δx = 0.004 m，h = 0.02 m，Δt = 3e−5 s，采样 0.06 s，63 001 个流体粒子；500²：Δx = 0.002 m，h = 0.01 m，Δt = 1.5e−5 s，采样 0.045 s，251 001 个流体粒子（adami 与 adami_eos 全部失败，`tables.md` 里这两组只有第一行和最后两行有值，各次的值在 `runs.csv`）；1000²：Δx = 0.001 m，h = 0.005 m，Δt = 7.5e−6 s，采样 0.0525 s，1 002 001 个流体粒子，各组 1 次（adami 与 adami_eos 都失败，同 500²）；3-D（`d3/`，算例 `hydrostatic_3d_n48_gtilt_{crossing,adami}`，同 th551 B3）：Δx = 0.02083 m，h = 0.0833 m，Δt = 1.25e−4 s，采样 0.125 s，110 592 个流体粒子，H_s = 1 m，H_g = 1.648 m（adami_eos 全部失败）。
