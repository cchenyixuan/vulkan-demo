# 同心球之间的 Couette 流（三维，三角形网格）：论文 5.6 的数据

由 `experiment/wall_crossing/spherical_couette.py` 生成：
- `cases`：写网格和算例；
- `check`：加载器的确认；
- `run`：运行并累积统计；
- `export`：剖面和子午面场；
- `finish`：`runs.csv` 和 `history_<run>.csv`。

报告是 `claude/spherical_couette_report.md`。求解器的计算、着色器和默认值都没有改，加载器也没有改（第 1 节）。

## 算例

- **几何**：
  - 内球 R₁ = 0.5 m，外球 R₂ = 1 m，球心在原点。
  - 两个球都只由三角形网格给出，没有解析图元：`cases/general_geometry/spherical_couette_r<R₁/h>_re1/outer.obj`、`inner.obj`，OBJ 不入库，`cases` 重写。
  - 网格是 icosphere（二十面体逐次四分、新顶点推到球面上），分到没有一条边长于 Δx，实际边长 0.69–0.83 Δx。
  - 再把顶点整体缩放，使网格围住的体积等于球的体积。这是第二期"网格围住球的体积"那一版的做法（`mesh_shapes.sphere_3d(equal_volume=True)`）。
- **区域**：`geometry.mesh.files` 两项：
  - `outer.obj`：流体在里面，物体 0，静止；
  - `inner.obj`：流体在外面（`fluid: outside`，加载器把这个文件的法向反过来），物体 1。
  - 物体 1 绕 z 轴以 Ω 转动，转动中心是原点。
  - 壁面、流体的填充和交点都用加载器对网格的默认值（等深层、圆角、泊松撒种加按层松弛；`flush` 填充加松弛；交点 `unified`），算例里不写这些键。
- **参数**（与论文表 5.2 相同的部分：δ = 0.1，KCG，ξ = 0.001，ε² = 0.0025h²，PST 0.1 / 0.0005，整理每 1000 步；没有体积约束）：

  | 运行 | R₁/h | h = 4Δx | Δx | Ω（s⁻¹） | ν（m²/s） | Re = ΩR₁(R₂ − R₁)/ν | c₀（m/s） | C_CFL | Δt（s） | 马赫数 ΩR₁/c₀ | νΔt/Δx² | 黏性时间 (R₂ − R₁)²/ν |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | `r10_re1` | 10 | 0.05 | 0.0125 | 0.2 | 0.05 | 1 | 10 | 0.15 | 7.5e-4 | 0.01 | 0.24 | 5 s |
  | `r10_re0p25` | 10 | 0.05 | 0.0125 | 0.05 | 0.05 | 0.25 | 10 | 0.15 | 7.5e-4 | 0.0025 | 0.24 | 5 s |
  | `r5_re1` | 5 | 0.1 | 0.025 | 0.2 | 0.05 | 1 | 10 | 0.15 | 1.5e-3 | 0.01 | 0.12 | 5 s |
  | `r10_re0p25_c2p5`（补测 B） | 10 | 0.05 | 0.0125 | 0.05 | 0.05 | 0.25 | 2.5 | 0.0375 | 7.5e-4 | 0.01 | 0.24 | 5 s |

  - ρ₀ = 1000 kg/m³，μ = ρ₀ν = 50 Pa·s。
  - Re = 0.25 的运行改的是 Ω，ν 不变。这样 Δt、νΔt/Δx²、黏性时间和全部粒子都与主算例相同，只差速度的大小。
  - `r10_re0p25_c2p5`（2026-12-08 补测 B）：与 `r10_re0p25` 只差 c₀ 和 C_CFL，各除以 4，Δt 不变，马赫数回到主算例的 0.01。算例 `cases/general_geometry/spherical_couette_r10_re0p25_c2p5/case.yaml`，网格和材料用 `r10_re1` 的。
- **精确解**（Stokes）：
  - v_φ = ΩR₁³(R₂³/r² − r) sinθ / (R₂³ − R₁³)，其余分量为零；
  - 内球受到的力矩 T = 8πμΩR₁³R₂³ / (R₂³ − R₁³)：Ω = 0.2 时是 35.903916 N·m，Ω = 0.05 时是 8.975979 N·m。

## 运行

- 每个运行一次，在 1 号卡（uuid ae137c66…，不接显示器）上，从静止起跑。
- 环境变量：
  - `V7_WALL_CROSSING_SPLIT_DISPATCH=0`：本机跑网格算例的既定做法，第二期第十一轮定的，不改结果；
  - `V7_FLUID_RELAX_DEVICE=1`：加载时的松弛在同一张卡上算。
- 运行器是 `spherical_couette.py run`，用生产用的链（`chain_runner.run_chain`，一个分片，两步在途）。每 1000 步（一次整理）读回一次流体，这就是一个"样本"：R₁/h = 10 时每 0.75 s 一个，R₁/h = 5 时每 1.5 s 一个。
- **区间和平稳**：
  - 一个区间是 2 个黏性时间，即 10 s。
  - 误差 e（见下）逐区间算。从某个区间起，之后每两个相邻区间的 e 变化都小于 5 %，就算从它起平稳；这是 Taylor–Couette 长跑的判法。
  - 运行在 t ≥ 50 s（10 个黏性时间）、且最后一对区间也过时停，最多跑到 150 s。
- **平均窗口**是平稳起的那些区间。
- `r10_re1_first` 是主算例的第一次运行：它存的子午面样本格式不对，所以重跑了一次，即 `r10_re1`；第一次的其余量照样给出，可以看作重复运行。见报告。
- 可选的双卡运行 `r10_re1_k2`：主算例在 0 号 + 1 号卡上，权重 1:1，同样的环境变量。
- **2026-12-08 的补测**，两个运行都在 1 号卡上，从静止起跑，用 `run --end-time 70.5 --window-start 50`：
  - `--end-time 70.5`：不管平稳的判据，跑到 t = 70.5 s 的样本为止。判据照算，结果记在 `summary.json` 和 `history_<run>.csv` 的表头里。
  - `--window-start 50`：平均窗口固定为 50 s 起的区间，即 50–60、60–70 两个区间，样本 t = 50.25–69.75 s。这与主算例 `r10_re1` 的窗口相同（它按判据从 50 s 起平稳，在 70.5 s 停）。
  - 运行：
    - `r10_re0p25_c2p5`（B）：Re = 0.25，c₀ = 2.5；
    - `r10_re0p25_t70p5`（C）：就是 `r10_re0p25` 的算例（c₀ = 10），跑到 70.5 s。原来的 `r10_re0p25` 没有检查点，所以从静止重跑；原来那次（到 50.25 s，窗口 30–50.25 s）的数据不动。

## 量的定义

- **v_φ 误差** `vphi_error`（主量，Taylor–Couette 的定义）：
  - 把窗口里每个样本的每个流体粒子放进子午面上 Δx × Δx 的轴对称箱 (ρ, z)；
  - 每个箱取 v_φ 的平均和精确解在各粒子自己位置上的平均；
  - e = √(Σ_b N_b (⟨v_φ⟩_b − ⟨v_精确⟩_b)² / Σ_b N_b ⟨v_精确²⟩_b)，即各箱均值之差的均方根除以精确场在粒子上的均方根。
  - `vphi_error_particles`：逐粒子、逐样本的同一比值，含粒子各自的涨落。
- **子午面速度** `vmerid_rms`：各箱 (⟨v_ρ⟩, ⟨v_z⟩) 的大小的均方根（按粒子数加权），除以 ΩR₁。`vmerid_rms_particles`：逐粒子的。Stokes 解里它是零；Re > 0 时有一个 O(Re) 的二次流。
- **力矩**，两种算法，都对窗口里全部样本的最小二乘法方程求和：
  - `torque_wall`：第二期转动球测试的算法（`rotor_run.py`）。对内球表面外 2h 以内的流体粒子拟合 v_φ = aρ + bρ/r³，T = 8πμb。
  - `torque_fit`：剖面拟合。对 ρ ≥ 2h 的全部流体粒子（离开转轴，那里 v_φ/ρ 被放大），拟合每个粒子的角速度 ω = v_φ/(r sinθ) = A + B/r³，不加权，T = 8πμB。
  - 两者都不是壁面力的求和：求解器不存壁面力。
- **离壁最小距离**：流体粒子到两个精确球面（不是网格）的距离 r − R₁ 和 R₂ − r 的最小值，整个运行里取最小，以 Δx 为单位。
- **每秒步数**：只算推进的时间，不含读回和统计的时间。`throughput_fluid` = 流体粒子数 × 每秒步数；粒子池里只有流体。

## 文件

**`runs.csv`**：每个运行一行。任务书要的列在前，后面多给几列：
- `run`、`devices`：运行名和卡数；
- `R1_over_h`、`Re`、`nu`、`Omega`、`c0`、`C_CFL`、`dt`：参数；
- `steps`、`fluid_particles`、`wall_particles`（都在壁面存储里）、`t_end`；
- `window`：平均窗口（s）；
- `torque_exact`、`torque_wall`、`torque_fit`（N·m），两种力矩的偏差（%）；
- `vphi_error`、`vmerid_rms`；
- `lost`：丢的粒子数；
- `min_wall_distance`（Δx）；
- `steps_per_second`。
- 另给：`throughput_fluid`、两个逐粒子的量、内外两个壁面各自的最小距离、梯度和修正回退计数、溢出计数、停止的原因。

- `c0`、`C_CFL` 是各运行自己的值（补测 B 的是 2.5、0.0375）。

**`same_window.csv`**（2026-12-08 补测）：`spherical_couette.py compare`。`r10_re1`、`r10_re0p25_c2p5`、`r10_re0p25_t70p5` 三个运行在同一窗口（50–60、60–70 两个区间，样本 50.25–69.75 s）上的量，直接由各运行的区间累积量相加得到：
- `vphi_error`、`vphi_error_particles`：v_φ 误差，分箱的和逐粒子的；
- `torque_wall`、`torque_fit` 及其偏差（%）：两种力矩；
- `vmerid_rms`：子午面速度，以 ΩR₁ 计；`vmerid_rms_m_per_s` 是同一个量的绝对值（m/s）；
- `vmerid_near`、`vmerid_far`：子午面速度分开算。
  - 近壁一组是箱心离较近的球面小于 2Δx 的那些 (ρ, z) 箱，其余的箱算"以外"。
  - 每个箱取窗口里的时间平均流 (⟨v_ρ⟩, ⟨v_z⟩)，再按粒子数加权取均方根。
  - 单位 m/s，`*_over_omega_R1` 是除以 ΩR₁ 的值。
  - `particle_fraction_near` 是近壁那些箱里的粒子样本占全部的份额。
  - 按箱心分组是近似的：一个箱的半对角线是 0.71Δx。
- `steady_test_start_interval`：按判据（相邻两个区间的 e 变化都小于 5 %）平稳的起始区间；空的就是到 70 s 还没过。
- 另有丢粒子和回退的计数。

**`same_window_intervals.csv`**：同样三个运行的逐区间历史，列同上。`in_window` 标出属于共同窗口的区间。

**`history_<run>.csv`**：逐区间（10 s）的上述各量。
- 另有动能、离壁最小距离、存活粒子数、回退计数；
- `change` = 本区间的 e / 前一区间的 e − 1；
- `in_window`：这个区间是否在平均窗口里。

**`profiles/<run>_equator.csv`、`<run>_theta45.csv`**：v_φ 的径向剖面，窗口里时间平均。
- 箱宽 Δx/2，从 R₁ 到 R₂。
- 粒子的取法：
  - 赤道：全部 |z| < h 的流体粒子；
  - θ = 45°：z > 0、离 θ = 45° 的锥面小于 h 的流体粒子。
- 列：
  - `r`、`r_over_R1`：箱心；
  - `particle_samples`：箱里的粒子数 × 样本数；
  - `v_phi`：箱里的平均；
  - `exact_particles`：精确解在各粒子自己 (r, θ) 上的平均，与 `v_phi` 直接可比；
  - `exact_centre`：精确解在箱心和 θ = 90° / 45° 上的值，画曲线用；
  - `difference_over_omega_R1` = (`v_phi` − `exact_particles`)/(ΩR₁)。

**`field/meridional_<run>.npz`**：子午面（x–z 平面，y = 0）上的场。
- 键：
  - `x`、`z`：各 401 个节点，−1 到 1 m；
  - `v_phi`、`v_meridional`、`v_phi_exact`：401 × 401，float32，下标 [j, i] = (z_j, x_i)，单位 m/s；
  - `valid`：bool；
  - `description`：说明文字。
- 插值：窗口里每隔一个样本，取 |y| < h 的流体粒子，做线性移动最小二乘（Wendland C4，支撑半径 h，只用流体粒子），插的是速度的三个笛卡尔分量，各样本的结果再平均。
  - 平面上 v_phi = sign(x)·v_y，v_meridional = |(v_x, v_z)|。
- `valid` = R₁ + Δx/2 ≤ r ≤ R₂ − Δx/2，即只到最外层流体粒子为止，不外推。
- 离壁 1–2Δx 以内只有一侧有粒子：主算例的 91,856 个有效节点里，有 13 个的 v_meridional 超过 0.01ΩR₁，都在内球的极点旁、离壁不到 1Δx。离壁 2Δx 以外，v_φ 与精确解之差的均方根是 6.0e-4 ΩR₁（R₁/h = 10，Re = 1）。

## 复现

```bash
.venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette cases
V7_WALL_CROSSING_SPLIT_DISPATCH=0 V7_FLUID_RELAX_DEVICE=1 \
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette run --run r10_re1 --device 1 --uuid ae137c668a40f5acaab90a83f7cda175
.venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette export --run r10_re1
.venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette finish
# 2026-12-08 的补测（B、C），然后同一窗口上的比较
V7_WALL_CROSSING_SPLIT_DISPATCH=0 V7_FLUID_RELAX_DEVICE=1 \
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette run --run r10_re0p25_c2p5 --device 1 \
    --uuid ae137c668a40f5acaab90a83f7cda175 --end-time 70.5 --window-start 50
V7_WALL_CROSSING_SPLIT_DISPATCH=0 V7_FLUID_RELAX_DEVICE=1 \
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette run --run r10_re0p25 --name r10_re0p25_t70p5 \
    --device 1 --uuid ae137c668a40f5acaab90a83f7cda175 --end-time 70.5 --window-start 50
.venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette export --run r10_re0p25_c2p5
.venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette export --run r10_re0p25 --name r10_re0p25_t70p5
.venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette finish
.venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette compare
```

运行目录在本机的 `logs/spherical_couette/<run>/`，不入库：`summary.json`、每个区间的累积量 `intervals/`、窗口的累积量 `window.npz`、子午面样本 `slabs.npz`、逐样本的 `samples.csv`。
