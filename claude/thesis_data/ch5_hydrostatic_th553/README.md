# 静水盒：三个短诊断的数据（th553）

由 `experiment/wall_crossing/th553_hydrostatic.py` 生成（运行本身用 `th552_hydrostatic.py run / queue`，不带 `--steady`，跑固定时长）；报告 `claude/hydrostatic_th553_report_20261206.md`。每个数都能从各表的 `run_id` 追到运行记录（开发树 `logs/wall_crossing/runs.jsonl`，本机，不入库）和运行目录（`logs/wall_crossing/hydrostatic/<name>/`：`summary.json`、`series.csv`、`final.npz`、`volume_constraint.jsonl`（约束开着时）；`logs/wall_crossing/th553_pairs/<name>/`：`summary.json`、`pairs.npz`，本机）。量的定义与 th552 相同的部分见 `claude/thesis_data/ch5_hydrostatic_steady/README.md` 与 `claude/thesis_data/ch5_hydrostatic/README.md`，这里只写新增和不同的。

## 构建与机器

- 分支 `v7-crossing-geometry-p2`。求解器：th552 的构建（1aa3ccfe，求解器与 5a85021d 相同）加上提交 eb55b54a 的诊断开关 `V7_ADAMI_VOLUME_CONSTRAINT`（默认关闭；canonical 体素表 200 步，crossing 与 adami 改动前后逐位相同，见 `checks/`）。`V7_DELTA_DENSITY` 是求解器原有的开关，没有改。
- 算例：提交 583736cf（四个新目录，只改约束那几行，见报告 0.3）。
- 运行从冻结的检出起：(a)、(c1) 与开关短跑核对从 `vulkan-demo-wall-crossing-th553run`（583736cf），(b) 从 `vulkan-demo-wall-crossing-th553runb`（eb55b54a），开关冒烟和 c0 从开发树（工具提交 bbbba166、385b9ac4、98085e81）；日志都写进开发树。
- 机器 DESKTOP-LDQTHT7；两张 NVIDIA GeForce RTX 5090，驱动 576.88（uuid fb83f0da…：卡 0，接显示器；ae137c66…：卡 1）。为了压墙钟，一张卡上常常同时跑两到三个运行（见 `campaign.log`），用时不可比；结果不受影响。

## 定义（新增的）

- **窗口值**：窗口 (a, b] 内各采样的平均（`windows`）；跑到窗口末端之前失败的运行不计。组的值 = 各运行窗口值的中位数。
- **突发**：t ≥ 1 s 以后第一个“全体流体均方根速度 > 0.02 m/s”的采样（安静的 adami_eos 在 1–3e−3，crossing 定常时 3-D 最大 5.5e−3；th552 的 adami_eos 失败前一两个采样都越过了 0.02）。
- **失败**：同 th552，流体丢失超过 1 % 或速度出现非有限值，运行到此为止。
- **最快粒子在内部的比例**：窗口内各采样中最快的流体粒子在“内部”（离每面墙都超过 0.052/1.004 个盒边长，th551 的 `region_of`）的比例。
- **电平、体积偏差**：同 th552（电平 = p − p_ref 对全体流体的平均；体积偏差 = Σ m/ρ ÷ Σ m/ρ0 − 1）。去电平压力误差的参考 p_ref 是体积为 Σ m/ρ0 的精确 Tait 静水解。**约束关掉时体积会漂**，而体积相差 θ 的两个 Tait 解去掉电平后还差一个近似线性的场（θ = 6.4e−4 时均方根 1.85 Pa，1.7e−4 时 0.50 Pa）；`reference_check.md` 给出 (a) 各运行末态对两种参考（Σ m/ρ0 的与自身体积的）的值。
- **c0**：第 n、n + 1 步每个流体粒子存的 float32 密度（原样读回，不加偏移），按粒子编号对齐；|Δ| 以前一步值的 ULP 计（同号同一指数段时就是位模式之差）。“死区”= 半个 ρ0 的 ULP ÷ Δt，变化率小于它的增量写不进去。

## 文件

| 目录 / 文件 | 内容 |
|---|---|
| `a_constraint_off/{d3,n250,n500}/windows.{md,csv}` | (a) crossing 关约束与 th552 同组开约束的运行（250² 另加本轮补跑的开约束对照 `th553_a_n250_crossing_on_r01`，因为 th552 的 250² 运行最长到 90 s），报告的窗口；每次运行一行（`windows.csv`：到达 t、失败 t、首次丢失 t、丢失数、曾在盒外数、突发 t、t ≥ 1 s 后均方根速度的最大、末态电平与体积偏差，各窗口的 `<窗口>:<量>`） |
| `a_constraint_off/reference_check.md` | (a) 各运行末态对两种参考的去电平压力误差（`reference-check`） |
| `b_adami_eos_constraint/{d3,n500}/windows.{md,csv}` | (b) adami_eos 加约束与 th552 的 adami_eos（无约束）、crossing（有约束） |
| `c0/pairs.md` | (c0) 相邻两步的密度：逐位不变的比例（全体 / ≥5Δx / 近壁）、\|Δ\| 的 ULP 分布与分位数、变化率均方根、死区（`pairs-table`） |
| `c1/{n250,n500,n1000,d3}/windows.{md,csv}` | (c1) crossing 差值存储与 th552 同组默认存储的运行，报告的窗口 |
| `checks/*.compare` | 新开关的默认路径逐位对照：canonical 体素表 200 步，old = 583736cf，new = eb55b54a，crossing 与 adami，各构建两次 |
| `checks/c1_first_step_storage.md` | 差值存储的核对：从同一初态（ρ = 1000）走一步，默认存储写入的值对每个粒子都等于 float32(1000 + 差值存储的增量)，按离壁距离分带；以及第 1→2 步两种存储的变化率之差（`rates-compare --initial-density 1000`） |
| `campaign.log` | 运行日记（`logs/wall_crossing/th553_master.log` 的副本） |

常数：250²：Δx = 0.004 m，h = 0.02 m，Δt = 3e−5 s，采样 0.06 s，63 001 个流体粒子；500²：Δx = 0.002 m，h = 0.01 m，Δt = 1.5e−5 s，采样 0.045 s，251 001 个；1000²：Δx = 0.001 m，h = 0.005 m，Δt = 7.5e−6 s，采样 0.0525 s，1 002 001 个；3-D（`hydrostatic_3d_n48_gtilt_*`）：Δx = 0.02083 m，h = 0.0833 m，Δt = 1.25e−4 s，采样 0.125 s，110 592 个流体粒子。体积约束（开着时，全是默认设置）：松弛时间 1 s，名义更新间隔 0.2 s，向下取整到整理周期的整数倍（250² 每 0.18 s，500² 与 1000² 每 0.195 s，3-D 每 0.125 s），`gpu_mean_volume`，积分项开（T_I = 4 s）。
