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

（第二部分进行中，每完成一项补上。）
