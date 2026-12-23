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
- 主算例的 91,856 个有效节点里，有 13 个的 v_meridional 超过 0.01ΩR₁，都在内球北极旁（θ < 6°，离内球 0.5–2.9Δx）。离壁 2Δx 以外，v_φ 与精确解之差的均方根是 6.0e-4 ΩR₁（R₁/h = 10，Re = 1）。
  - （2026-12-08 更正）这 13 个节点原先归因于"离壁 1–2Δx 以内只有一侧有粒子"，这个解释不成立：南极同样是单侧插值，那里不到 1e-3 ΩR₁。
  - 实际原因：北极 θ ≈ 2.6°、φ ≈ 125° 处壁面粒子的支撑偏弱，经过那里的流体粒子离壁只有约 0.33Δx，间或带上沿法向的大速度（窗口里最大 4ΩR₁）。去掉这些粒子后，北极的最大值降到 2.3e-3 ΩR₁。见 `pole/` 和 `claude/spherical_couette_pole_report.md`。

### `pole/`：内球两极的局部流动（2026-12-08）

报告在 `claude/spherical_couette_pole_report.md`。

**极冠**：
- 指到 z 轴的夹角（北极取 θ，南极取 180° − θ）小于 10°，并且到内球网格的有向距离（求解器自己的 `MeshSurface.signed_distance`，流体一侧为正）小于 4Δx 的区域。
- 速度分量：θ 从 +z 量，给出 v_r、v_θ、v_φ。另给 `v_toward_axis`：北极取 −v_θ，南极取 +v_θ，正值指向转轴，两极可以直接比较。
- 长度用 m，速度用 m/s，密度用 kg/m³，压力用 Pa；列名带 `_over_...` 的是无量纲量。

**文件**：

| 文件 | 内容 |
|---|---|
| `intervals_polar_bins.csv` | 每个运行、每个 10 s 区间：极冠里的 (ρ, z) 箱中，时间平均子午面速度的最大值、所在的箱及该箱的 v_z，各极冠的均方根 |
| `window_particles_<run>.csv` | `r10_re1`、`r10_re1_k2` 窗口里存下的 13 个薄片样本（\|y\| < h，51–69 s，每 1.5 s 一个）中极冠的每个流体粒子：位置、距离、速度分量、密度、压力 |
| `window_summary_<run>.csv` | 同上，每个样本、每极一行：粒子数，子午面速度的最大值、均方根，超过 0.01ΩR₁ 的个数，最快和离壁最近的粒子，密度与压力的范围 |
| `early_particles_r10_re1_pole_t20.csv.gz`、`early_summary_r10_re1_pole_t20.csv` | 重跑（从静止到 20.25 s）每 0.75 s 一个样本、完整三维极冠的同样两张表；t = 0 是加载后的状态，没有密度 |
| `early_rerun_vs_r10_re1.json` | 重跑前两个区间的累积量与原运行的比较：不是逐位相同 |
| `walls_caps.csv` | 极冠里内球的每个壁面粒子：位置、在网格后的深度、层号、最近邻间距（全部壁面中 / 同层中）、起作用的平面数（c_k < 0 的个数）、c₁ 与 c₂、κ_j·h 与 κ_j·R₁（以记录里存的值为准）、棱 / 回退 / 凹角三个标记、镜像位移的长度、体积 |
| `walls_summary.csv` | 按北极、南极以及 40–50° 的参照带分组的统计 |
| `walls_mesh_summary.json`、`mesh_cap_vertices.csv` | 两极的网格：顶点、三角形、价、棱长；南北两组壁面粒子的镜像检验 |
| `support_low_spots.csv` | 壁面支撑最弱的点：内、外球各取前 40 个（彼此至少隔 2Δx） |
| `support_caps_map.csv` | 内球两个极冠上壁面支撑的 (角度, φ) 图 |
| `support_under_fast_particles.csv` | 各运行薄片里每个快粒子（\|v\| > 0.15 m/s）脚下的壁面支撑 |
| `first_layer_vs_support.csv` | 重跑的极冠里，第一层流体到壁面的距离按脚下壁面支撑分档；附 Spearman 秩相关 |
| `support_summary.json` | 上面四项的汇总 |
| `meridional_components_<run>.npz` | 子午面场重新导出，多存了时间平均的 v_x、v_y、v_z，以及 v_r、v_θ。用的是窗口里存下的全部 13 个薄片样本；运行只存了窗口 27 个样本中隔一个的那些。v_phi 与 v_meridional 与 `field/` 中的文件逐值相同 |
| `field_caps_<run>.csv` | 场在极冠节点上的 v_r、v_θ、子午面速度；同一组节点再算一次，算时去掉子午面速度超过 0.05ΩR₁ 的粒子 |

**壁面支撑**：
- 定义为 Σ_j V_j W(\|x − x_j\|, h)，只对壁面粒子求和。W 是求解器的三维 Wendland C4（支撑半径 h），已归一化：在实心壁深处为 1，在平直的满壁面上约为 0.5。
- 取值的点在离球面 0.35Δx 的流体一侧，球半径用网格顶点的半径。
- 壁面就是 `r10_re1` 加载出的那一套：壁面用固定种子生成，加载结果是确定的；重跑时把加载出的全部壁面导出到了 `logs/spherical_couette/r10_re1_pole_t20/pole_walls.npz`。

### `fast/`：近壁快粒子的机理（2026-12-08）

报告在 `claude/spherical_couette_fast_report.md`。

**用词**：
- **球**：离粒子较近的那个球（`inner` = R₁，转动；`outer` = R₂）。
- **距离**：到那个球的网格的有向距离，单位 Δx。追踪表里用的是着色器自己取的 σ_i（纹理线性采样减去二阶项）。
- **v_away**：速度沿壁面法向、指向流体一侧的分量（内球 +v_r，外球 −v_r），m/s。
- **子午面速度**：|(v_ρ, v_z)|。流动本身的子午面速度只有约 1e-4 m/s。
- **快粒子**：子午面速度 > 0.05 m/s。另一个门槛是 0.2 m/s。
  - 任务书要的 |v| 计数也给了。但 Re = 1 时 ΩR₁ = 0.1 m/s，内球旁的正常流动就超过 0.05 m/s，所以区分快粒子用的是子午面速度。
- **壁面支撑**：定义同 `pole/`，`percent` 是相对该球中位数的偏差。
- **粘性步数 KΔt**：邻居不动时，粒子的粘性加速度是 a_v = −K (v_i − v_ref)，K = K_流体 + K_壁面（3 × 3）。
  - 一步的踢 v += Δt·a_v 把速度差乘上 (1 − KΔt)，所以 KΔt > 2 时速度差逐步变号并且放大。
  - S = KΔx²/ν 与 Δt 无关，KΔt = S × νΔt/Δx²。表里的 S 和 KΔt 取 K 的最大特征值，另给法向–法向分量。

**文件**：

| 文件 | 内容 |
|---|---|
| `existing_samples.csv` | 原有七个运行的每个样本：全场最大 \|v\|（当时只存了数值，没存位置）、到两个球的最小距离 |
| `existing_intervals.csv` | 同上，每个 10 s 区间：区间内各样本最大 \|v\| 的最大 / 中位 / 最小，超过 0.2 m/s 的样本数，全场逐粒子子午面均方根 |
| `existing_slab_samples.csv` | 原有运行存下的薄片样本（\|y\| < h，约占流体的 6 %）：薄片里最快的粒子及其位置（哪个球、θ、φ、距离、脚下的壁面支撑）、它是不是全场最快的那个、薄片内的各项计数、去掉快粒子前后的逐粒子子午面均方根 |
| `existing_fast_particles.csv` | 薄片里每个快粒子：位置、速度、v_away、密度、压力及其与薄片中位压力之差 |
| `existing_fast_signs.csv` | 薄片里 \|v_away\| > 0.05 m/s 的粒子样本，按"向外 / 向内"和"低压 / 高压"分成四类的个数 |
| `support_distribution.csv` | 两种间距、两个球面上壁面支撑的分布：中位数、各分位、最小、最大、标准差、偏差超过各门槛的面积份额；另有 C 重做的壁面两行 |
| `support_weakest.csv` | 每个球面最弱的 20 个点（彼此至少隔 2Δx） |
| `support_summary.json` | 各球面的中位数和极值，以及所用的壁面文件 |
| `short_summary.csv` | 四个短运行各一行：样本数、全场最大 \|v\|、有快粒子的样本数、快粒子数、位点数、相邻样本对数与其中 v_away 变号的对数、方向与压力的两类计数、去掉快粒子前后的逐粒子子午面均方根 |
| `short_samples_<run>.csv` | 短运行的每个样本（全场）：\|v\| 最大的粒子和子午面速度最大的粒子（位置、距离、支撑、v_away、密度、压力）、各项计数、均方根 |
| `short_sites_<run>.csv` | 快粒子的位点（第一层里 \|v_away\| > 0.05 m/s 的粒子，按脚下位置 2Δx 以内归为一处）：位置、支撑、活动的样本数、相邻样本对数、变号的对数、逐样本的符号串 |
| `short_site_samples_<run>.csv` | 每个位点、每个活动样本里最快的第一层粒子：v_away、距离、密度、压力 |
| `trace_summary.csv` | 每次逐步追踪一行：步数、距离范围、\|v_away\|、变号的步数、粘性项所占份额、−aΔt/v、粘性步数、主机复算与 GPU 的偏差、单粒子一步映射的特征值 |
| `trace_<run>_event<k>.csv` | 一次追踪的逐步表（200 步）：被追踪粒子的距离、v_away、密度、压力；GPU 读回的法向加速度与主机复算的四项（流体 / 壁面的压力项和粘性项）；密度变化的 GPU 值与主机的四项（连续方程的流体 / 壁面部分、扩散的流体 / 壁面部分）；位移、粒子位移修正（shift）；壁面各对 1/t_ij 的最小 / 加权平均 / 最大；修正矩阵和 A_f 的行列式与条件数；粘性步数；−aΔt/v；两步的增长率 |
| `trace_<run>_event<k>_neighbours.csv.gz` | 同一次追踪里，被追踪粒子 h 以内每个流体粒子每一步的位置、距离、速度、密度、压力。只有 A 的三次和 B′、C 各第一次有这张表（每张未压缩约 4 MB） |
| `trace_<run>_event<k>_neighbour_summary.csv` | 每个邻居相邻两步速度变化的平均和最大值，从大到小排 |
| `trace_<run>_event<k>_jacobian.csv` | 邻居不动时，被追踪粒子一步映射 (x, v, ρ) → (x′, v′, ρ′) 的特征值：两个相位、它们的平均、Δt 减半、Δt × 0.75、沿法向挪动 −0.3…+0.3Δx；同一位置的 S、粘性步数和 1/t_ij 的最大值 |
| `stability_first_layer.csv` | 短运行极冠里每个第一层流体粒子（离内球 < 0.6Δx）的 S、KΔt、距离、脚下的支撑、速度 |
| `stability_by_distance.csv` | 上表按距离每 0.02Δx 分档：S 的中位 / 最小 / 最大，KΔt，超过 2 的份额，快粒子数 |
| `stability_by_layer.csv` | 追踪第一步时，被追踪粒子 h 以内每个流体粒子的 S，连同它到壁面的距离和壁面对数。离壁超过 h 的就是内部的值 |
| `figures/*.png` | R₁/h = 10 的局部图（`spherical_couette_views.py`）：壳层与流体的截面（初始状态、运行中）、截面与正视的对照及同层最近邻距离的直方图、外球壳最弱点的正视图、内球北极的正视图 |

**追踪表的时刻**：第 n 步之后读回的是 x_(n+1)、v_(n+1/2)、ρ_(n+1)、P_(n+1)，以及力这一遍在这个状态上算出的 a_(n+1)（下一步的踢用它）。密度的变化用的是这一步的 x、v 和上一步的 ρ。

### `final/`：三级分辨率的最终运行（论文 5.6.3，2026-12-08）

报告在 `claude/spherical_couette_final_report.md`。

**三个运行**：除下表的几处外，都与 `r10_re1` 相同（Re = 1，c₀ = 10 m/s，表 5.2 的常数，默认壁面层，没有体积约束），νΔt/Δx² 一律 0.12。

| 运行 | R₁/h | Δx (m) | h = 4Δx (m) | C_CFL | Δt (s) | 整理间隔（步） | 卡 | 网格（内 / 外，三角形） |
|---|---|---|---|---|---|---|---|---|
| `f20` | 20 | 6.25e-3 | 0.025 | 0.0375 | 9.375e-5 | 1000 | 本机两张 | 327,680 / 1,310,720 |
| `f10` | 10 | 1.25e-2 | 0.05 | 0.075 | 3.75e-4 | 1000 | 远端一张 | 81,920 / 327,680 |
| `f5` | 5 | 2.5e-2 | 0.1 | 0.15 | 1.5e-3 | 500 | 远端一张 | 20,480 / 81,920 |

- **网格**：`f10`、`f5` 用 `r10_re1`、`r5_re1` 的网格。`f20` 的网格由 `cases` 写进 `cases/general_geometry/spherical_couette_f20/`，做法相同：二十面体逐次四分到棱长 ≤ Δx，再缩放到围住球的体积。
- **`f5` 的整理间隔**改成 500 步：样本只能取在整理边界上，500 步正好 0.75 s。整理只改粒子的排列顺序，结果只差舍入。
- **样本**：每 0.75 s 一个（`--sample-time 0.75`）。
- **平稳判据**：与原来相同（10 s 一个区间，相邻区间 e 的变化小于 5 %，最早 50 s 停）。
- **窗口**：停下时的最后两个区间，即 20 s（`--window-intervals 2`）。
- **样本的保存**：每个样本的 |y| < h 薄片都单独存（`--slab-files`），场用窗口里的全部样本。

**每个子目录**（`final/f20/`、`final/f10/`、`final/f5/`）：

| 文件 | 内容 |
|---|---|
| `runs.csv` | 汇总一行：列与上面的 `runs.csv` 相同，最后加 `mesh_triangles`（两个网格的三角形数之和） |
| `history_<run>.csv` | 各区间的历程，与上面的 `history_<run>.csv` 相同 |
| `profiles/<run>_equator.csv`、`profiles/<run>_theta45.csv` | 赤道与 45° 剖面，与上面的 `profiles/` 相同 |
| `field/meridional_<run>.npz` | y = 0 平面的场，与上面的 `field/` 相同；用窗口里的全部样本 |
| `bins_<run>.npz` | 算 v_φ 误差用的 (ρ, z) 箱（Δx × Δx）在窗口上的时间平均：粒子样本数、v_φ、精确值及其平方、v_ρ、v_z；`description` 写了 e 的算法 |
| `samples_<run>.csv` | 每个样本：全场最大 \|v\| 及其位置，子午面速度的最大值，超过 0.2 m/s（\|v\|）和超过 0.05 / 0.2 m/s（子午面速度）的粒子数，到两个球的最小距离，回退和溢出计数 |

### `final/f20d/`：F20 的续跑，密度存成 ρ − ρ₀（2026-12-10）

原 F20 的子午面速度带着违反质量守恒的系统偏差（下一节）。原因是密度按绝对值存成 float32 的精度。`f20d` 从原 F20 在 t = 60 s 的检查点接着跑到 90 s，只多一个环境变量 `V7_DELTA_DENSITY=1`（密度存成 ρ − ρ₀，缺省关闭），其余与 `f20` 相同。

- **窗口**：70–90 s（两个区间，26 个样本）。60–70 s 留给切换后的过渡。
- **历程**：`history_f20d.csv` 的前 6 个区间（0–60 s）是原 F20 的；第 6 个区间只含开关打开之后的 13 个样本（60.75–69.75 s）。
- **`runs.csv` 的最小离壁距离**是全程的（含原运行的 0–60 s）。
- 文件与其余三个子目录相同。**画子午面流动的图用这里的 `field/meridional_f20d.npz` 和 `bins_f20d.npz`，不要用 `final/f20/` 的。**

### `counter/`：两个球反向转动（论文 5.6.2，2026-12-23）

报告在 `claude/spherical_couette_counter_report.md`。工况取自 Munson 和 Joseph 1971（J. Fluid Mech. 49，289–303）图 7。

**算例**：几何、网格、壁面粒子和流体填充与 `final/` 的三级逐个相同（R₁ = 0.5 m，R₂ = 1 m），不同的只有下面几项。

- **转动**：内球 Ω₁ = 2 rad/s，外球 Ω₂ = −1 rad/s，都绕 z 轴，都从 t = 0 起转；流体从静止开始。外球的转动是物体表第 0 行的 `angular_velocity`，壁面粒子存的是最近的表面点上的 Ω₂ × x。
- **黏度**：ν = 0.004 m²/s。Re = Ω₁R₁(R₂ − R₁)/ν = 125，按 Munson 和 Joseph 的定义 Ω₁R₂²/ν = 500。c₀ = 10 m/s，马赫数 0.1。
- **时间步**：C_CFL = 0.15。
- **开关**：`V7_DELTA_DENSITY=1`（密度存成 ρ − ρ₀）和 `V7_WALL_CROSSING_SPLIT_DISPATCH=0`。不开体积约束。

| 运行 | R₁/h | Δx (m) | Δt (s) | νΔt/Δx² | 整理间隔（步） | 步数 | 卡 |
|---|---|---|---|---|---|---|---|
| `cr_f5` | 5 | 0.025 | 1.5e-3 | 0.0096 | 250 | 37 000 | 本机一张 |
| `cr_f10` | 10 | 0.0125 | 7.5e-4 | 0.0192 | 500 | 74 000 | 本机一张 |
| `cr_f20` | 20 | 0.00625 | 3.75e-4 | 0.0384 | 1000 | 148 000 | 本机两张 |

- **样本**：每 0.375 s 一个（样本只能取在整理边界上，所以整理间隔随 Δt 改）。跑到 55.5 s，窗口 45–55.5 s，28 个样本：45.0、45.375、……、55.125 s。55.5 s 的样本只用来结束运行，不进窗口。
- **`cr_f20` 分两段跑完**：第一段在 t = 37.5 s 被停掉，第二段从 t = 30 s 的检查点接着跑。各文件里 30 s 之后的数据都来自第二段。
- **速度是整步的。** 跳蛙格式存的是半步速度 v_(n−1/2)。这里每个样本都加上 a_nΔt/2，换到与位置同一时刻的 v_n。`final/` 用的是存储值；`bins_*.npz` 里的 `v_rho_half_kick` 可以换回去。
- **Stokes 解**：v_φ = r sinθ (A + B/r³)，B = (Ω₁ − Ω₂)R₁³R₂³/(R₂³ − R₁³)，A = Ω₁ − B/R₁³。力矩 8πμB = 43.0847 N·m。
- **注意**：`runs.csv` 和 `history_*.csv` 里的 `torque_wall`、`torque_fit` 假定 ω = A + B/r³，在这里不成立，不要用；力矩用 `torque_flux_*.csv`。`vphi_error` 在这里是流动本身与 Stokes 解的差，不是误差。

**每个子目录**（`counter/cr_f5/`、`counter/cr_f10/`、`counter/cr_f20/`）：`runs.csv`、`history_<run>.csv`、`profiles/`、`field/meridional_<run>.npz`、`samples_<run>.csv` 与 `final/` 的一套相同（速度阈值按 Ω₁R₁ = 1 m/s 放大：|v| 超过 2 m/s，子午面速度超过 0.5 和 2 m/s）。其余文件：

| 文件 | 内容 |
|---|---|
| `bins_<run>.npz` | `final/` 的各列，另加 `v_rho_v_phi`、`v_z_v_phi`（⟨v_ρ v_φ⟩、⟨v_z v_φ⟩）、`rho_mean`、`z_mean`（箱内粒子的平均位置）、`v_rho_half_kick`（a_ρΔt/2 的平均）。`v_phi_exact` 是上面的 Stokes 解 |
| `torque_flux_<run>.csv` | 穿过球面 r/R₁ = 1.1、1.2、……、1.9 的角动量通量 T(r) = ∮ r sinθ [ρ₀⟨v_r v_φ⟩ − μ r ∂(⟨v_φ⟩/r)/∂r] dA：对流、黏性两部分与总和，用全间隙拟合和局部拟合各算一遍 |
| `comparison_<run>.csv` | 与谱方法参照解的对照：力矩、子午面速度的均方根和最大值、两个涡的 ψ 极值、v_φ 与 Stokes 解之差的均方根 |
| `sectors_<run>.csv` | 方位角 8 个扇区各自的 (ρ, z) 平均：子午面速度均方根（窗口、前半、后半），v_φ 与全周平均之差的均方根除以 Ω₁R₁ |
| `sectors_<run>.npz` | 各扇区在有粒子的箱上的 v_φ、v_ρ、v_z 和粒子样本数 |
| `analysis_<run>.json` | 上面几个表的全部数字，加平稳的证据、ψ 极值的位置和拟合的设置 |

`counter/comparison.csv` 把各级放在一起。

**力矩和 ψ 的算法**（`experiment/wall_crossing/spherical_couette_counter.py`）：
- v_φ 减去 Stokes 解之后的差和乘积 ⟨v_r v_φ⟩，用 sinθ Σ c_jk T_k(s) P_j(cosθ) 对全部箱做加权最小二乘拟合（s 是间隙里的径向坐标，T 是 Chebyshev 多项式，P 是 Legendre 多项式），再在球面上做 Gauss–Legendre 积分。Stokes 部分的力矩解析给出。
- 流函数 ψ = Σ c_nk (1 − s²) T_k(s) (1 − μ²) P_n′(μ)，μ = cosθ，对各箱的 (v_ρ, v_z) 拟合：v_r = (∂ψ/∂θ)/(r² sinθ)，v_θ = −(∂ψ/∂r)/(r sinθ)。ψ 在两个球面和转轴上是零。
- 箱均值不是一点的值，所以拟合时基函数也在箱内取平均。
- 阶数（径向 × 角向）：`cr_f5` 是 18 × 16，其余 24 × 24，用自检选定。
- **自检**（`selftest`）：已知流场放在各级自己的粒子位置上，28 个样本，加 5 mm/s 噪声。

### `strain/`：F20 子午面速度里违反质量守恒的系统偏差（2026-12-09）

报告在 `claude/spherical_couette_strain_report.md`。工具是 `experiment/wall_crossing/spherical_couette_strain.py`。

**守恒矩**（原点在球心，ρ 是到 z 轴的距离，⟨·⟩ 是对流体粒子的平均）：

- `mean_radial` = ⟨v_ρ⟩，单位 ΩR₁；
- `radial_moment` = ⟨ρv_ρ⟩/⟨ρ²⟩，`axial_moment` = ⟨zv_z⟩/⟨z²⟩，单位 ΩR₁/R₁；
- `strain` = ⟨ρv_ρ − 2zv_z⟩/⟨ρ² + 4z²⟩，即均匀应变 a(ρe_ρ − 2ze_z) 的拟合值，单位 ΩR₁/R₁。

**四个量**（检查点和短运行的表里，列名以它们开头）：

- `velocity`：整步时刻的速度 v_n = v_(n−1/2) + a_nΔt/2；
- `shift`：粒子位移量 shift_n/Δt；
- `intended`：两者之和，即下一步应有的位移 /Δt；
- `actual`：下一步实际的位移 /Δt（float32 的踢和漂移在主机上重演），同样扣掉 a_nΔt/2。

`runs/` 里 R₁/h = 5 的前四个运行（`strain_f5`、`strain_f5_dt4`、`strain_f5_dt16`、`strain_f5_dt16_compensated`）是定义改动之前跑的，`velocity` 是 v_(n+1/2)，`actual` 没有扣 a_nΔt/2；每个文件的首行写着它自己的定义。

| 文件 | 内容 |
|---|---|
| `intervals.csv` | 三级和 `f20d` 的每个 10 s 区间：区间里每个样本的全部流体粒子（运行存下的 (ρ, z) 箱的和，粒子的 ρ、z 取箱心），存的速度 v_(n−1/2)；另有南北半球各自的矩、按箱粒子数算的 ⟨ρ²⟩、⟨z²⟩、逐粒子的 v_φ 误差。`f20d` 的前 6 个区间就是 `f20` 的 |
| `spectral_comparison.csv` | `final/` 下四个运行的环文件和平面文件与 Re = 1 谱解的比较：e_vec / e_speed、均方根之比、守恒矩、四个分区的比。用的是用户提供的 `spheres_axisymmetric.py` 和 `compare_meridional_spectral.py`（不在本仓库里），列的定义见后者的说明 |
| `slab_samples_<run>.csv` | 每个已存的薄片样本（\|y\| < h，存的速度），每个粒子按所在圆环落在薄片里的份额的倒数加权；分组：全部、南北半球、x 的正负两半；另有 v_φ 误差和子午面均方根。`f20d` 是 F20 密度存成差值的续跑 |
| `state_f20.json` | F20 在 t = 60 s 的检查点：行数、每张卡的行数和 x 范围、位置重复数、一步里各坐标低于半个 float32 间隔的份额 |
| `state_f20_groups.csv` | 同一个检查点，全部粒子：四个量的矩，按卡、半球、8 个方位角扇区分组 |
| `state_f20_binades.csv` | 同一个检查点，按 \|z\| 的二进制档：z 的 float32 间隔，v_zΔt、shift_z 及两者之和低于半个间隔的份额，z 一步不变的份额，朝两极方向的平均分量 |
| `runs/<name>.csv` | 短运行每个样本的全粒子矩（四个量，按组），加 v_φ 误差、子午面均方根、z 一步不变的份额 |
| `runs/<name>_summary.json` | 该运行的设置和用时 |
| `runs/<name>_consecutive.json` | GPU 上相邻两步读回实测的位移：与主机重演逐粒子相同的份额，各量的矩 |
| `figures/history_final_runs.png` | 三级的 a 和 v_φ 误差随时间 |
| `figures/time_step_series_f5.png` | R₁/h = 5 的时间步对照：v、shift/Δt、实际位移的 a 随时间 |
| `figures/f20_restart.png` | 原 F20 与续跑 `f20d` 的 a 和 v_φ 误差随时间（薄片样本），以及续跑头 0.84 s 的全粒子 a |

**短运行**（`runs/`）：

| 名字 | 算例 | 设置 |
|---|---|---|
| `strain_f5` | `f5` | Δt = 1.5e-3 s，一张卡，从静止到 20 s |
| `strain_f5_dt4` | `f5_dt4` | Δt/4 = 3.75e-4 s |
| `strain_f5_dt16` | `f5_dt16` | Δt/16 = 9.375e-5 s |
| `strain_f5_dt16_compensated` | `f5_dt16` | 同上，`V7_POSITION_COMPENSATION=1` |
| `strain_f5_dt16_delta_density` | `f5_dt16` | 同上，`V7_DELTA_DENSITY=1` |
| `strain_f20_consecutive` | `f20` | 从 F20 的检查点（t = 60 s）起 1000 步，两张卡，默认设置；相邻两步的实测 |
| `strain_f20_delta_density` | `f20` | 从同一个检查点起，`V7_DELTA_DENSITY=1`，到 60.84 s（中途停掉） |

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
# 2026-12-08 两极：r10_re1 重跑到 20 s，导出极冠与壁面（--pole-cap 缺省关闭），然后分析
V7_WALL_CROSSING_SPLIT_DISPATCH=0 V7_FLUID_RELAX_DEVICE=1 \
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette run --run r10_re1 --name r10_re1_pole_t20 \
    --device 1 --uuid ae137c668a40f5acaab90a83f7cda175 --end-time 20 --pole-cap 15
for command in intervals walls early window support field; do
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_pole $command
done
# 2026-12-08 快粒子：四个短运行（整理间隔 1001，到 30 s；三个选项都缺省关闭），然后分析
for run in r5_re1_d1001_c5 r10_re1_d1001 r10_re1_d1001_cfl0p075 r10_re1_d1001_walls; do
    V7_WALL_CROSSING_SPLIT_DISPATCH=0 V7_FLUID_RELAX_DEVICE=1 \
        .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette run --run $run --device 1 \
        --uuid ae137c668a40f5acaab90a83f7cda175 --end-time 30 --pole-cap 15 --fast-speed 0.05 \
        --trace-steps 200 --trace-speed 0.05 --trace-events 3
done
.venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_fast support --walls-run r10_re1_d1001_walls
for command in existing short trace stability; do
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_fast $command
done
.venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_views    # figures/；初始状态那张要先把加载结果存成 r10_re1_initial_state.npz
# 2026-12-08 三级分辨率的最终运行（新选项都缺省关闭）；f20 在本机两张卡上，f10、f5 各在一张卡上
OPTIONS="--sample-time 0.75 --slab-every 1 --slab-files --window-intervals 2 --checkpoint --fast-speed 0.05"
V7_WALL_CROSSING_SPLIT_DISPATCH=0 V7_FLUID_RELAX_DEVICE=1 \
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette run --run f20 --device 0,1 \
    --uuid fb83f0dafd9e1d38dc05e7ae643e22a8 --uuid ae137c668a40f5acaab90a83f7cda175 $OPTIONS --case-cache f20_case.pkl
V7_WALL_CROSSING_SPLIT_DISPATCH=0 .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette run --run f10 --device 0 $OPTIONS
V7_WALL_CROSSING_SPLIT_DISPATCH=0 .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette run --run f5 --device 0 $OPTIONS
for run in f20 f10 f5; do
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette export --run $run --data final/$run --field-samples 1000
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette finish --data final/$run --runs $run
done
# 2026-12-09 守恒矩（strain/）：已存数据的分析，然后短运行（每个都要 V7_WALL_CROSSING_SPLIT_DISPATCH=0）
STRAIN=".venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_strain"
$STRAIN intervals; $STRAIN slabs; $STRAIN state --run f20
for spec in "f5 strain_f5 1" "f5_dt4 strain_f5_dt4 1" "f5_dt16 strain_f5_dt16 2"; do
    set -- $spec; $STRAIN run --run $1 --name $2 --device 1 --end-time 20 --sample-cadences $3
done
V7_POSITION_COMPENSATION=1 $STRAIN run --run f5_dt16 --name strain_f5_dt16_compensated --device 0 --end-time 20 --sample-cadences 2
V7_DELTA_DENSITY=1 $STRAIN run --run f5_dt16 --name strain_f5_dt16_delta_density --device 0 --end-time 20 --sample-cadences 2
F20="--run f20 --device 0,1 --restart-run f20 --case-cache logs/spherical_couette/f20_case.pkl"
$STRAIN run $F20 --name strain_f20_consecutive --end-time 60.09 --consecutive
V7_DELTA_DENSITY=1 $STRAIN run $F20 --name strain_f20_delta_density --end-time 62
$STRAIN collect --names strain_f5,strain_f5_dt4,strain_f5_dt16,strain_f5_dt16_compensated,strain_f5_dt16_delta_density,strain_f20_consecutive,strain_f20_delta_density
# 2026-12-10 F20 的续跑（密度存成 rho - rho0）：从 f20 的检查点到 80.25 s，再从它自己的检查点到 90 s
RUN="--run f20 --name f20d --device 0,1 --sample-time 0.75 --slab-every 1 --slab-files --fast-speed 0.05 --checkpoint --window-start 70 --case-cache logs/spherical_couette/f20_case.pkl"
V7_DELTA_DENSITY=1 V7_WALL_CROSSING_SPLIT_DISPATCH=0 .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette run $RUN --end-time 80.25 --resume-from f20 --resume-drop-open-interval
V7_DELTA_DENSITY=1 V7_WALL_CROSSING_SPLIT_DISPATCH=0 .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette run $RUN --end-time 90 --resume
.venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette export --run f20 --name f20d --data final/f20d --field-samples 1000
.venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette finish --data final/f20d --runs f20d
$STRAIN intervals --runs f5,f10,f20,f20d=f20; $STRAIN slabs --runs f20d=f20
$STRAIN figures
# 2026-12-23 两个球反向转动（counter/）：先自检和核对，再运行；cr_f20 用两张卡（实际用 --checkpoint-every 10，中途用 --resume 续跑过一次）
COUNTER=".venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette_counter"
OPTIONS="--interval 0.75 --end-time 55.5 --window-start 45 --slab-every 1 --slab-files --slab-start 45 --fast-speed 0.5 --checkpoint --checkpoint-every 20"
for run in cr_f5 cr_f10 cr_f20; do
    V7_FLUID_RELAX_DEVICE=1 .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette check --run $run --case-cache logs/spherical_couette/${run}_case.pkl
    $COUNTER selftest --run $run --case-cache logs/spherical_couette/${run}_case.pkl
done
for run in cr_f10 cr_f5 cr_f20; do
    device=1; [ $run = cr_f20 ] && device=0,1
    V7_DELTA_DENSITY=1 V7_WALL_CROSSING_SPLIT_DISPATCH=0 .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette run --run $run --device $device $OPTIONS --case-cache logs/spherical_couette/${run}_case.pkl
    $COUNTER gate --name $run
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette export --run $run --data counter/$run --field-samples 1000
    .venv/Scripts/python.exe -m experiment.wall_crossing.spherical_couette finish --data counter/$run --runs $run
    $COUNTER export --name $run
done
$COUNTER table
```

运行目录在本机的 `logs/spherical_couette/<run>/`，不入库：`summary.json`、每个区间的累积量 `intervals/`、窗口的累积量 `window.npz`、子午面样本 `slabs.npz`、逐样本的 `samples.csv`。
