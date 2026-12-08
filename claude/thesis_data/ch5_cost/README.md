# 代价与多设备：论文 5.5.4 的数据

由 `experiment/wall_crossing/ch5_cost.py` 生成：
- `cases` 写 crossing 的算例；
- `single` 和 `dual` 做 A、B 的计时；
- `packets` 记 halo 包；
- `steady` 分析 C；
- `finish` 出这里的表。

包大小用的外挂脚本是 `experiment/wall_crossing/ch5_cost_packets.py`。报告是 `claude/cost_thesis_data_report.md`。

两种求解器都没有改：计算、着色器和默认值一律未动。工具只是把各自现成的计时入口当子进程起起来，再读它们打印的东西。

（结果和例外见报告第 0 节；这里只写来源、方法和各列的含义。）

## 两种求解器的构建

| 名字 | 用途 | 检出（本机） | 提交 / 标签 | 计时入口 |
|---|---|---|---|---|
| crossing | 带穿越比例壁面和壁面存储的求解器，5.5.1 和二维方腔重跑时的构建 | `vulkan-demo-wall-crossing-th554run`（冻结，干净） | `v7-crossing-geometry-p2` 的 8fc99303（th554） | `experiment/v7/_run_v7_chain_bench.py`：单卡 1 个分片，双卡 2 个分片 |
| halo，单卡 | 第 4 章的单设备求解器 | `vulkan-demo-v7-single`（HEAD 5dfaac45，求解器文件与标签逐字节相同） | 标签 `v7-single-rc4.1`（786e2d47） | `_run_single_baseline_bench.py --solver v7_single`，即第 4 章 4.6 节单设备测量用的计时器 |
| halo，双卡 | 第 4 章的链式代码 | `vulkan-demo-e8`（`experiment/v7` 的树与标签相同，37f99f2b） | 标签 `v7-rc4`（cb3c9f5c） | `experiment/v7/_run_v7_chain_bench.py` |

- crossing 没有单设备版本，所以它的单卡值用链式代码的单分片。
- halo 的单卡值用的是单设备版本。第 4 章测过，同一 halo 求解器"链式单分片 / 单设备"在 1M–32M 上是 98.6–99.98 %（§5.1 的参照比；1M 最低，4M 以上 ≥ 99.76 %）。所以单卡的 crossing / halo 比值里，含有这一点链式开销。

## 机器

- 第 4 章单设备测量用的那台工作站：两块 RTX 5090，Ryzen 9 9950X，Windows 11，32 GB 内存。
- 驱动 576.88，与第 4 章测量时相同。
- 卡的编号：
  - 0 号卡（uuid fb83f0da…）接着显示器；
  - 1 号卡（uuid ae137c66…）不接显示器。
- 单卡的计时都在 1 号卡上；双卡用 0 号和 1 号，权重 1:1。
- 每次运行前，工具都会等到两块卡上没有别的 Python 进程、且 1 号卡的利用率连续两秒是 0。计时期间不跑别的任务，也没有用远端。
- nvidia-smi 每秒记一次时钟、功率、温度和利用率，存在本机的 `logs/ch5_cost/<single|dual>/telemetry.csv`。

## 算例

- **形状**：第 4 章表 mgpu-cases 的对齐算例 `cases/aligned/cavity2d_n<N>`、`cavity3d_n<N>`。
  - 方形，流体 1000²、1440²、2000²、2840²、4000²、5640²：h = 5Δx，墙 11 层；
  - 立方体，流体 152³、192³、244³、312³：h = 4Δx，墙 4 层。
  - 共同的常数：C_CFL = 0.15，c₀ = 100 m/s。
  - case.yaml 是 `v7-rc4` 标签里的文件（逐字节核对过）；粒子 OBJ 是第 4 章那批运行用过的文件（硬链接，没有重新生成）。
- **crossing 的算例** `cases/aligned/<算例>_crossing/case.yaml`：
  - 同一个文件，加 `numerics.wall_boundary: crossing`（continuity extrapolate），没有体积约束那一段（总体积约束关）；
  - OBJ 引用 halo 算例的，所以流体点阵完全相同。
  - 加载器把 OBJ 里的墙粒子拿出粒子池，离流体盒 h 以内的放进壁面存储，更深的丢掉。所以 crossing 的粒子池里只有流体。
- **核对用的两个 halo 算例**（只跑 halo）：
  - `check_2d_8m` = `cases/lid_driven_cavity_2d_8m`：第 4 章图 single_gpu_throughput 的 8M 点，两步在途 806.06 M/s，范围 805.51–806.84；
  - `check_3d_8m_b4` = `cases/cavity3d_8m_b4`：第 4 章表 kernelcost 的三维算例，9,129,329 个粒子，每步 58.4 ms。
  - 两个都是 v7-single 检出里的文件。

## 测量方法（第 4 章 4.6 节的单设备测量）

- 三次交错：第几次在最外层，里面按算例从小到大，每个算例里两种求解器的先后每次轮换一位。
- 两步在途：单设备计时器 `--in-flight 2`，链式计时器 `--depth 2`。
- 不做逐核计时：链式计时器不加 `--anatomy`；单设备计时器本来就没有计时器。验证层关闭。
- 预热 1000 步，不计时。计时窗口的步数是 1000 的倍数（每 1000 步一次整理），并且 ≥ 约 20 s：

  | 算例 | 1000² | 1440² | 2000² | 2840² | 4000² | 5640² | 152³ | 192³ | 244³ | 312³ | 两个核对算例 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | 单卡 | 10 000 | 6 000 | 4 000 | 2 000 | 2 000 | 2 000 | 2 000 | 2 000 | 1 000 | 1 000 | 2 000 |
  | 双卡 | — | — | — | 4 000 | — | 2 000 | — | — | 1 000 | 1 000 | — |

- 每步时间 = 窗口墙钟时间 / 窗口步数。两个计时器都是在 GPU 队列排空后取窗口两端的时间。
- 每次运行的检查：
  - 结束时粒子总数与开始相同（drift = 0）；
  - 溢出计数为 0；
  - 链式计时器还查帧戳和远迁移计数，并做接缝检查。
  - 例外：双卡的 5640² 和 312³ 关了接缝检查，见下文"例外"。
- **吞吐量**：每秒的粒子步数，有两种计数。
  - `throughput_pool`：粒子池里的粒子 × 每秒步数，即第 4 章的定义。halo 求解器的池里含它的墙粒子，crossing 的池里只有流体。
  - `throughput_fluid`：流体粒子 × 每秒步数。

## 例外：主机内存

这台机器有 32 GB 内存，其中约 22 GB 被别的程序占着。C 盘只剩约 3 GB，页面文件长不大。在这种情况下：
- crossing 的链式代码在初始化时，主机上分配不到内存（`MemoryError`，在 `_build_initial_data` / `_wall_store_payloads`），所以以下几次没有跑成：
  - 5640² 单卡；
  - 312³ 单卡和双卡。
- halo 求解器在这几个算例上都能跑。
- 双卡的 5640² 和 312³，链式计时器在计时结束之后的接缝检查要把整块缓冲读回主机，这一步也会内存不足。所以这两个算例的双卡运行，两种求解器都加了 `--no-seam-check`。粒子守恒、溢出、帧戳和远迁移这几项检查照做。

**2026-12-08 补测**：主机内存腾出来以后，补测了这三项。
- 开始前（13:37）主机的状态：可用物理内存 16.0 GiB（共 31.1），可用提交量 24.7 GiB（上限 44.6 = 内存 + 页面文件），C 盘剩 11.4 GiB。
- 三项都装载成功，没有 `MemoryError`。
- 方法与第一次相同：三次交替，halo 与 crossing 轮换先后。halo 在同一批里重测了，作为 crossing 的参照。
  - 重测的 halo 记作 `halo_remeasured`，单列；
  - 第一次的 halo 值都不动，`throughput.csv` 仍是第一次的 81 行。
  - `throughput_summary.csv` 原有的行里只有 crossing 5640² 双卡的效率填上了（原来空着，因为没有单卡值）。
- 双卡 312³ 仍关接缝检查，与第一次的协议相同。
- 每次运行都记了主机内存，见 `throughput_supplement.csv`。

## 文件和各列

（各 CSV 开头以 `#` 起头的几行也写了说明。）

**`throughput.csv`**：每次计时一行。
- `solver`：crossing / halo。
- `machine`、`driver`：机器和驱动。
- `gpu`：用的卡。
- `devices`：1 或 2。
- `case`：square_N / cube_N / 两个核对算例。
- `fluid_particles`：流体粒子数。
- `wall_particles`、`wall_particles_where`：墙粒子数，以及它们在哪里。halo 的在粒子池（pool）里，是 OBJ 的全部墙粒子；crossing 的在壁面存储（store）里，是加载器保留的、离流体盒 h 以内的那些。
- `pool_particles`：粒子池里的粒子数。
- `trial`：第几次（1–3）。
- `steps`：计时窗口的步数。
- `ms_per_step`：每步毫秒数。
- `throughput_pool`、`throughput_fluid`：两种计数下的吞吐量（粒子步/秒）。

**`throughput_summary.csv`**：每个 (solver, devices, case) 一行，可以直接画吞吐量对粒子数的图。
- 三次的平均和范围（最小、最大）。
- `ratio_pool_crossing_over_halo`、`ratio_fluid_crossing_over_halo`：同设备数、同算例下 crossing / halo 的比值，两种计数各一个。值是平均值之比；min、max 是逐次比值（第 k 次对第 k 次）的范围。两种求解器的行上都写。
- `efficiency_two_cards`：双卡吞吐量 /（2 × 同一求解器 A 中的单卡吞吐量）。这是任务书里的备选定义，不是第 4 章式 (mgpu-eta)：本机找不到第 4 章的原文。
  - 两种计数给出同一个效率，因为两边乘的是同一个粒子数。
  - min、max 是每次双卡运行对单卡平均值的范围。
- `campaign`：`2026-12-07` 是第一次的 A/B，`2026-12-08` 是补测。
  - 补测的 crossing 行，`ratio_*` 对的是同一批重测的 halo（`halo_remeasured`），逐次配对。
  - `ratio_pool_vs_first_campaign_halo`、`ratio_fluid_vs_first_campaign_halo` 对的是第一次的 halo 平均值，平均值之比。
  - 第一次的 halo 行原样保留；5640² 单卡、312³ 单卡和双卡这几行上 `ratio_*` 仍是空的，因为同一批里没有 crossing。
  - crossing 5640² 双卡是第一次测的，它的效率用的是补测的单卡值，两批之间隔了约一天。

**`throughput_supplement.csv`**（2026-12-08 补测）：补测的每次运行一行。
- 前面的列同 `throughput.csv`，`solver` 为 crossing 或 `halo_remeasured`；
- `campaign`、`status`、`exit_code`、`memory_error`、`wall_seconds`；
- 主机内存（GiB，Windows 自己的数，`experiment/wall_crossing/host_memory.py` 每 0.5 s 采一次）：
  - `start_*`：运行前系统的可用物理内存、可用提交量、提交上限、C 盘剩余空间；
  - `load_private_max_gib`、`load_private_max_at_seconds`：装载阶段求解器进程私有提交量的最大值（采样值）和时刻（从启动算起的秒数）；
  - `load_end_seconds`：装载结束的时刻。私有提交量在最大值之后第一次落到推进时的平台（`plateau_private_gib`，运行中间一半的中位数）的 1 % 以内，就算装载结束。
  - `load_commit_available_min_gib`、`load_physical_available_min_gib`：装载阶段系统的最少可用提交量和物理内存；
  - `private_peak_gib`、`working_set_peak_gib`：Windows 记的整个运行中进程私有提交量和工作集的峰值。单卡的链式计时器在运行结束时还要读回一次，峰值可能在那里，所以它是装载峰值的上界。
  - `physical_available_min_gib`、`commit_available_min_gib`：整个运行中系统的最少可用量。

**`halo.csv`**：B 中每个方向（s0_to_s1 = 0 号卡发给 1 号卡）每步的 halo 包。
- `bytes_per_step_mean/min/max`：计时运行里工作线程实际拷贝的字节数，即包里有效的部分。每次运行先取它自己全部步数的平均，再对三次运行取平均和范围。
- `particles_per_step`、`particles_inner_layer`、`particles_outer_layer`、`particles_migrants`：另外跑的一次不计时的运行。开了求解器现成的诊断 `V7_POOL_PEAKS=1`（默认关），工作线程逐步读包里各区段的有效槽数：两层 ghost（inner、outer）和迁移粒子。这里是它们的平均值。
- `bytes_per_step_packet_run`：同一次不计时运行里的字节数，用来核对。
- `bytes_per_layer_particle`、`bytes_per_migrant`：每个粒子占的字节数。
- `fixed_bytes_per_step`：每步固定要拷的字节数：体素表、计数字和帧戳，整段拷贝。
- `dma_bytes_per_step`：整块暂存区的大小，每步读回一次、上传一次。
- halo 求解器的 ghost 层里带着它的墙粒子；crossing 的只带流体粒子。

**`steady_devices.csv`**：C 的两次运行。
- N = 100 的立方体：流体 101³，Re = 1000，h = 4Δx，crossing，体积约束关，从静止跑到 t = 52 L/U。
- 单卡在 1 号卡，双卡在 0 号 + 1 号，权重 1:1。都用 th554 构建的 `box_run`，参数与 5.5.3 的 N = 100 长跑相同：
  - 每 0.1 记一行（box_run 取到整理周期的整数倍，实际每 2000 步 = 0.12 一行）；
  - 每 0.5 记一次细管和中心线；
  - 每 5 存一个检查点；
  - 速度超过 1.5 U 或粒子出盒就停。
- `window`、`records`：分析窗口 44 ≤ t ≤ 52，以及窗口里的细管记录数。
- `u_min`、`v_max`、`v_min` 及其偏差：
  - 用 ch5_cube 的直接拟合（报告 15.2 的方法 (iii)），把窗口里的细管记录合在一起拟合；
  - 偏差 = 100(|值| / |Albensoeder–Kuhlmann 表 10| − 1)，负的表示比参照弱。
- `kinetic_energy_mean`：窗口里每 0.12 一行（67 行）的动能的平均。动能是求解器的 Σ m|v|²/2，对流体求和，取自 `series.csv`。
- `lost_particles`：初始流体粒子数减去整个运行中最小的存活数。
- `*_sem_percent`：逐记录拟合的标准差 / √记录数，以参照值的百分数表示。记录之间有相关，所以这个数可能偏小。
- `gradient_fallbacks`、`correction_fallbacks`：求解器整个运行中的回退计数。
- `outside_box_maximum`：出盒粒子数的最大值。
- `overflow`：溢出计数。
- 第 5.5.3 节长跑的平台值、同设备数下的重复离散，写在报告里，不在这张表里。

## 复现

```bash
# 一次性：crossing 的算例（开发检出 + 冻结检出）
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost cases
# A、B 和包（两块卡上不能有别的任务）
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost single --skip square_5640:crossing,cube_312:crossing
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost dual --skip cube_312:crossing
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost packets
# C：冻结检出里的 box_run（命令见报告第 1 节），然后
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost steady
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost finish
# 2026-12-08 补测：32M 级（新选项都缺省关），然后再 finish
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost single --only square_5640,cube_312 \
    --out-name single_supplement --memory-trace --stop-on-memory-error
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost dual --only cube_312 \
    --out-name dual_supplement --memory-trace --stop-on-memory-error
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost packets --only cube_312 --memory-trace
.venv/Scripts/python.exe -m experiment.wall_crossing.ch5_cost finish
```

运行日志、每次运行的 JSON 记录、遥测、C 的细管和检查点都在本机的 `logs/ch5_cost/` 下，不入库。
