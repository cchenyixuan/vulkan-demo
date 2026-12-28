# 自由面格式：让求解器正确处理自由面，溃坝结果与 DualSPHysics v6.0 对齐

2026-12-28。起因：溃坝场图里看到空洞（那是画法问题），顺着查出现行格式下水体体积膨胀；随后的要求是「让求解器支持自由液面，并实现与 DualSPHysics 类似的溃坝精度」。算例是 SPHERIC test 2 水箱带障碍物的三维溃坝（`cases/dambreak3d_dx444_adami`、`cases/dambreak3d_dx222_adami`，adami 壁面），参照是 DualSPHysics v6.0 在同一水箱、同一间距上的两次运行（它的原装设置和与我们对等的设置）。

**状态：4.44 mm 上已完成并核对；2.22 mm（返修用的分辨率）的运行和三次重复的计时正在跑，第 4 节和第 6 节待补。代码已在 v13 本地提交，未推送。**

## 结论

1. **现行格式在自由面上有六处问题，互相掩盖。** 最显眼的是水体膨胀：与 DualSPHysics 比，水位高约 3 cm（10 % 到 17 %），粒子数密度只有静止排列的 0.73。闭域算例（论文里的全部算例）显示不出其中任何一处。
2. **新增一个自由面模式，放在新的构建变体里，默认关闭；原有的 SPIR-V 逐字节不变。** 三个算例选项：`numerics.free_surface: true`、`numerics.wall_slip: free`、`physics.initial_state: dam_break`，另加已有的 `numerics.wall_density_diffusion: none`。每一处都取自文献，阈值用文献值，没有针对本求解器调过。
3. **4.44 mm 上的结果**（两卡，0.45 s）：
   - 自由面高度与 DualSPHysics 的均方根差 2.8 到 5.6 mm（提取用的网格是 8.9 mm；现行格式是 31 到 36 mm；DualSPHysics 两种设置彼此差 2 到 4 mm）。
   - 前锋位置比 DualSPHysics 的对等设置远 1 到 4 cm，比它的原装设置远 2 到 9 cm（我们的粘性比它小，见第 5.3 节）。
   - 不丢粒子（DualSPHysics 对等设置剔除 1.2 %，原装设置 0）。粒子数密度 0.994（DualSPHysics 0.992 和 0.998）。
   - 靠后壁处的压力：半高与 DualSPHysics 相差 0.02 ρ₀gH 以内，底部高 0.02 到 0.08；随时间比它平滑。
4. **两卡与单卡一致**：动能四位有效数字相同，自由面高度的差不超过一个提取网格，切面检验数 0.02 到 1.28。
5. **Sun 等（2017）的阈值 0.4 仍是凭记忆取的**，原文我没能打开；0.75 和 Krimi 的 0.98 已核对。需要您下载原文核一下这个数。

## 1. 现行格式的六处问题

每一处都是在 4.44 mm 上用临时构建单独开关定位的（两卡，5,777 步）。

| # | 问题 | 现象（单独暴露时） | 证据 |
|---|---|---|---|
| 1 | 粒子位移沿浓度梯度把粒子推出自由面；位移不改密度，没有力抵抗 | 水体膨胀：侧面截面积比 DualSPHysics 大 14 % 到 22 %，水位高 28 到 35 mm，数密度 0.73 | 现行格式的运行 |
| 2 | 自由面那一层的压力梯度做了核梯度修正 | 把向外的位移限制住之后，表层粒子以 17 到 40 m/s 被甩出，丢 821 到 1,087 个 | 只把自由面层的压力梯度改成不修正：丢 0 个，不再飞溅 |
| 3 | 负压时改用压差形式 P_j − P_i 的开关 | 自由面下的压力整体偏低 0.3 到 0.6 ρ₀gH（负压粒子只感受压差，没有东西把压力水平定在零） | 全部改用 P_i + P_j：压力剖面与 DualSPHysics 的静水分布重合 |
| 4 | adami 壁面以 ρ₀ 参与密度扩散，在静水压下是密度的汇 | 水体整体被压密：0.43 s 时数密度 1.10 到 1.11 | 壁面不参与密度扩散：数密度 0.98 到 1.00 |
| 5 | 从均匀密度或静水密度起算 | 水柱里一个驻波，幅值 ±0.35 ρ₀gH，周期 27 ms，一直不衰减（第 4 处去掉后没有东西吸收它） | 从溃坝初始时刻的不可压压力场起算：底部压力单调平滑 |
| 6 | 壁面无滑移加 ν = 10⁻³ m²/s | 水舌在底面上被拖住：0.43 s 时动能比 DualSPHysics 低 30 %，前锋落后 17 cm | 壁面自由滑移：前锋 1.42 m（DualSPHysics 1.33 到 1.39 m） |

- 第 1 处和第 4 处方向相反（一个胀、一个缩），第 1 处和第 2 处互相掩盖（向外的位移恰好让自由面保持平静），第 4 处同时充当了压力波的吸收器。所以只改其中一两处，结果都会更糟：
  - 只加位移的自由面规则：飞溅、丢约 1,000 个粒子。
  - 只加浓度保护、或完全关位移：算崩（丢 92 万个）。
  - 改到第 3 处为止：压力对了，水体却被压密 10 %。
- 中间这些组合只存在于临时构建里，没有留在代码中。

## 2. 新格式

### 2.1 着色器里的部分：`numerics.free_surface: true`

说明写在 `experiment/v13/shaders/free_surface.glsl` 文件头。全部只用粒子自己已有的量，不加缓冲区，光环交换的内容不变。

- **自由面粒子的判别**：重整化矩阵 M_i = Σ V_j (r_j − r_i) ⊗ ∇W_ij 的最小特征值 λ_i ≤ 0.75（Marrone 等 2010）。内部约为 1，平的自由面上约 0.5。从已存的逆矩阵算：λ_i = 1 / 逆矩阵的最大特征值，对称 3 × 3 矩阵用闭式解。
- **自由面粒子不做核梯度修正**：连续性方程（第一遍）和压力、粘性、位移（第二遍）都取 L_i = I。内部粒子保持论文的格式。未修正的 (P_i + P_j)∇W 与未修正的散度是标准的弱可压格式，它的压力梯度自动满足自由面条件（Colagrossi、Antuono、Le Touzé 2009）。
- **压力项对所有粒子用对称形式 P_i + P_j**。
- **位移**（Sun 等 2017 的 δ⁺-SPH 规则）：λ_i < 0.4 不位移；0.4 ≤ λ_i ≤ 0.75 只保留切向分量 (I − n ⊗ n) δr，n 取 Σ ∇W_ij V_j 的方向；λ_i > 0.75 全量。再加 Krimi 等（2020，式 14）的保护：内部粒子的浓度 C_i = Σ W_ij V_j（含粒子自己）低于 0.98 时不位移。
- 需要融合的第一遍核（现在的默认）；排序拷贝和单遍格式没有这个构建，选了会报错。

### 2.2 壁面

- **`numerics.wall_density_diffusion: none`**（已有选项）：adami 壁面不参与密度扩散。加载器在 `free_surface: true` 加 adami 壁面时强制要求 `none` 或 `pressure`。
- **`numerics.wall_slip: free`**（新增）：流体粒子与壁面粒子之间不算粘性对（Adami 等 2012，第 2.3 节的自由滑移壁面）。默认 `no_slip` 不变。用于壁面边界层在这个间距下分辨不出来的流动。

### 2.3 初始状态：`physics.initial_state: dam_break`

水柱在释放瞬间的不可压压力场。速度为零时压力满足拉普拉斯方程，两个自由面上 p = 0，两个壁面上 ∂p/∂n = ρ g·n：

    p(x, z) = ρ₀ g (H − z) − (8 ρ₀ g H / π²) Σ_n cos(k_n z) cosh(k_n x) / ((2n + 1)² cosh(k_n L))，k_n = (2n + 1) π / (2H)

x 从后壁量起，z 从底面量起，L、H 是水柱的长和高。这是溃坝问题的经典级数（Colagrossi 和 Landrini 2003 给的是没有后壁的形式；把指数换成 cosh 就计入了后壁）。每个流体粒子取这个压力对应的密度。只适用于贴着后壁、沿 y 铺满的矩形水柱，重力沿 −z。

### 2.4 构建和开关

| 选项 | 构建变体 | 源文件里的宏 |
|---|---|---|
| `numerics.free_surface: true` | `force_free_surface`、`force_segment_free_surface`；第一遍的六个构建各加 `_free_surface` | `FREE_SURFACE` |
| `numerics.wall_slip: free` | `force_free_slip`、`force_segment_free_slip`，以及与上一行的组合 | `WALL_FREE_SLIP` |

- 共新增 16 个构建，各有一个 `_dynamic_grid` 版本。原有的 SPIR-V 文件逐字节不变（`git status` 无改动；`_test_seam_layout.py` 的 `check_spirv_current` 通过）。
- 算例生成器：`utils/geometry/_demo_dambreak_case.py --free-surface` 一次写入上面四项。
- 两个算例变体：`cases/dambreak3d_dx444_adami/case_free_surface.yaml`、`cases/dambreak3d_dx222_adami/case_free_surface.yaml`。

## 3. 结果：4.44 mm（两卡，动态均衡，5,777 步 = 0.45 s）

### 3.1 自由面

同一个工具、同一个定义提取两边的自由面（第 5.2 节）。参照是 DualSPHysics 两次运行的平均；均方根只在 x < 0.85 m 上算，避开障碍物处的飞溅。

侧面（y = 0.12 m，绕过障碍物）：

| 时刻 | 现行格式 | 自由面格式 | DualSPHysics 两种设置各自偏离其平均 |
|---|---|---|---|
| 0.117 s | 均方根 36.1 mm，平均 +30.0 mm | 均方根 2.8 mm，平均 +0.1 mm | 1.0 mm |
| 0.234 s | 31.1 mm，+28.3 mm | 3.9 mm，−0.7 mm | 1.9 mm |
| 0.350 s | 34.1 mm，+32.1 mm | 4.2 mm，−2.3 mm | 1.6 mm |
| 0.428 s | 36.0 mm，+34.5 mm | 5.6 mm，−3.2 mm | 1.8 mm |

中面（穿过障碍物）：自由面格式 3.6 / 4.9 / 5.7 / 5.4 mm，现行格式 38.4 / 30.8 / 33.3 / 34.9 mm。

前锋位置（侧面，m）：

| 时刻 | 现行格式 | 自由面格式 | DualSPHysics 对等 / 原装 |
|---|---|---|---|
| 0.117 s | 0.577 | 0.542 | 0.533 / 0.524 |
| 0.234 s | 0.799 | 0.826 | 0.808 / 0.799 |
| 0.350 s | 1.083 | 1.172 | 1.128 / 1.110 |
| 0.428 s | 1.279 | 1.421 | 1.394 / 1.332 |

图：`claude/figures/dam_dx444_surface_side.png`、`dam_dx444_surface_centre.png`、`dam_dx444_front.png`。

### 3.2 体积、粒子和压力

| | 现行格式 | 自由面格式 | DualSPHysics 对等 | DualSPHysics 原装 |
|---|---|---|---|---|
| 丢失或被剔除的流体粒子 | 0 | 0 | 11,010（1.2 %） | 0 |
| 侧面粒子数密度，0.428 s（满格的平均） | 0.728 | 0.994 | 0.992 | 0.998 |
| 同上，满格的 10 % 到 90 % 分位 | 0.571 到 0.867 | 0.953 到 1.031 | 0.883 到 1.097 | 0.923 到 1.077 |
| 侧面截面积，0.117 / 0.234 s（m²；初始 0.120） | 0.1382 / 0.1441 | 0.1217 / 0.1214 | 0.1216 / 0.1218 | 0.1214 / 0.1215 |

靠后壁一块水体（x 0.05 到 0.20 m）里的平均压力，除以 ρ₀gH，每 39 ms 一个值：

| | 0.039 s | 0.117 s | 0.195 s | 0.273 s | 0.351 s | 0.428 s |
|---|---|---|---|---|---|---|
| 底部（z < 0.03 m），自由面格式 | 0.72 | 0.85 | 0.81 | 0.71 | 0.62 | 0.55 |
| 底部，DualSPHysics 对等 | 0.65 | 0.80 | 0.73 | 0.64 | 0.54 | 0.53 |
| 半高（0.12 到 0.15 m），自由面格式 | 0.38 | 0.46 | 0.40 | 0.31 | 0.22 | 0.13 |
| 半高，DualSPHysics 对等 | 0.38 | 0.47 | 0.38 | 0.31 | 0.23 | 0.15 |

- 每 7.8 ms 采样的前 0.12 s（这一条用的是无滑移壁面的同一格式）：底部压力从 0.70 单调升到 0.86；DualSPHysics 在 0.61 到 0.82 之间有 ±0.07 的波动。
- 场图（`claude/figures/dam_dx444_free_surface_overview.png`，切面处的放大图 `dam_dx444_free_surface_seam_surface.png`）：自由面光滑，压力是静水分布，切面处看不出痕迹。
- 单卡运行的数密度是 0.992（0.953 到 1.029）。

### 3.3 两卡对单卡

同一配置在一张卡上再跑一遍：

- 流体粒子数都是 930,240，丢失都是 0。
- 平均动能：0.039 / 0.117 / 0.234 / 0.351 / 0.428 s 时两卡与单卡都是 0.0281 / 0.2117 / 0.5289 / 0.7375 / 0.8237 J/kg，四位数字相同。
- 前锋位置五个时刻全部相同。
- 自由面高度的差：侧面均方根不超过 1.6 mm，最大 8.9 mm（一个提取网格）。中面在 0.428 s 时障碍物迎水面上的爬升水舌两次运行不同（那里是飞溅，重复运行本来就不逐位相同），其余时刻与侧面同量级。
- 两卡运行的切面检验数（切面处的二阶差分与相邻列的比）：速度 0.02 到 1.28，压力和密度 0.10 到 0.79。

## 4. 结果：2.22 mm（返修用的分辨率）

（运行中，待补。）

## 5. 与 DualSPHysics 对比的方案

### 5.1 比什么

- **速度**：同一水箱、同一间距 2.22 mm、同一物理时间 0.45 s，单卡和双卡的用时。DualSPHysics 的三次重复已有（`claude/v13_dynamic_balance_results.md` 第 4.2 节），它的设置没变，数可以沿用；我们这边要用自由面配置重做（第 6 节）。
- **自由面**：DualSPHysics 在与我们相同的时刻输出粒子（`TimeOut` 取我们 2,500 步的时长 0.0974 s），两边提取自由面线，叠在一张四行的图上；再加一张前锋位置随时间的图。给出的数：自由面高度的均方根差和平均差、截面积、前锋位置。

### 5.2 自由面的定义（两边相同）

工具 `experiment/v13/analysis/dam_surface_compare.py`。在竖直平面 y = 常数两侧各 4 个间距内的流体粒子，按 2 × 2 个间距的网格在 (x, z) 上计数；一格里的粒子数达到静止排列的一半算「有水」。每一列的自由面取最长的一段连续有水格的顶端，这样飞溅、悬空的薄水舌和壁面处的空隙都按同一条规则排除。取两个平面：侧面 y = 0.12 m（壁面与障碍物正中，水流从这里绕过障碍物）和中面（穿过障碍物）。前锋是侧面上从后壁起连续水体的远端。坐标原点取在水箱内壁面上。

### 5.3 没有对齐的地方

| | DualSPHysics | 我们（自由面配置） |
|---|---|---|
| 粘性 | 人工粘性 α = 0.1，只对相互靠近的粒子对起作用；折合 ν = αhc/10，在 4.44 mm 上是 3.0 × 10⁻³，2.22 mm 上是 1.5 × 10⁻³ m²/s | 物理粘性 ν = 10⁻³ m²/s，所有粒子对（折合 α = 0.033 和 0.066） |
| 壁面 | 一层 DBC 粒子，粘性项里壁面速度为零 | 四层 adami 粒子，自由滑移 |
| 核与修正 | Wendland C2，无核梯度修正 | Wendland C4，内部有核梯度修正 |
| 初始密度 | 静水分布 | 溃坝初始时刻的不可压压力场 |
| 时间步 | 自适应 | 固定 |

- 粘性的影响量过：DualSPHysics 把 α 从 0.1 降到 0.01，0.117 s 时的动能从 0.187 升到 0.202 J/kg；我们（自由滑移）ν = 10⁻³ 是 0.212，ν = 3 × 10⁻³ 是 0.207。把我们的粘性取成它的折合值 3 × 10⁻³ 时，前锋四个时刻是 0.53 / 0.81 / 1.14 / 1.38 m，与它的对等设置（0.53 / 0.81 / 1.13 / 1.39 m）相差不到 1 cm。算例里的粘性没有改，仍是 10⁻³。
- DualSPHysics 压力波衰减得快，与它的粘性无关（α 改成 0.01 后压力序列几乎不变）；原因没有查。

## 6. 计时

（运行中，待补。）

## 7. 没有做、没有核对的

- **Sun 等（2017）的 0.4**：凭记忆，待核对原文。它只管飞溅粒子和射流尖端是否位移。
- **实验数据**：没有比。水箱是 DualSPHysics 算例包里的尺寸，包里没有这个三维算例的实验数据。
- **压力测点**：只比了一块水体里的平均压力，没有逐测点比。
- **0.45 s 之后**：没有跑。障碍物之后的流动、回流、长时间的体积漂移都没有看。
- **简单壁面（非 adami）、二维、其他自由面算例**：没有用自由面模式跑过。
- **闭域算例**：自由面模式默认关闭，它们用的构建没有变；没有在闭域算例上开自由面模式试过。
- **排序拷贝和单遍格式**：没有自由面构建。
- 中间各组合的运行（第 1 节的证据）用的是临时构建和临时算例文件，没有入库；数据在本机 `logs/v13/dam_fields_dx444_*`。

## 8. 文件

- 着色器：`experiment/v13/shaders/free_surface.glsl`（新），`force.comp`、`correction_density.comp`（`#ifdef FREE_SURFACE`、`#ifdef WALL_FREE_SLIP`）。
- 构建：`experiment/v13/compile_shaders_v13.py`（变体表），`experiment/v13/shaders/spv/*_free_surface*.comp.spv`、`*_free_slip*.comp.spv`。
- 选项：`experiment/v13/utils/case_v13.py`、`case_loader_v13.py`（含 `dam_break_column_densities`）、`simulator_v13.py`。
- 算例：两个 `case_free_surface.yaml`；生成器 `utils/geometry/_demo_dambreak_case.py --free-surface`。
- 分析：`experiment/v13/analysis/dam_surface_compare.py`（提取、出图、出表），`dam_fields_figure.py`（场图），`dambreak_trials.py --case-file`。
- DualSPHysics 的运行：`C:\Users\cchen\bench\dualsphysics_v6\runs\01_DamBreak\run_profile_case.sh`，输出 `DamEq444_out`、`DamOrig444_out`、`DamEq222_out`、`DamOrig222_out`（本机）。
- 图：`claude/figures/dam_dx444_*.png`、`dam_dx222_*.png`。

## 文献

- Marrone, Colagrossi, Le Touzé, Graziani (2010), Fast free-surface detection and level-set function definition in SPH solvers, J. Comput. Phys. 229.
- Colagrossi, Antuono, Le Touzé (2009), Theoretical considerations on the free-surface role in the SPH model, Phys. Rev. E 79.
- Sun, Colagrossi, Marrone, Zhang (2017), The δplus-SPH model, Comput. Methods Appl. Mech. Engrg. 315.（原文未能打开，阈值 0.4 待核对。）
- Krimi, Jandaghian, Shakibaeinia (2020), A WCSPH particle shifting strategy for simulating violent free surface flows, Water 12, 3189.（已读，式 9、14、15。）
- Adami, Hu, Adams (2012), A generalized wall boundary condition for SPH, J. Comput. Phys. 231.
- Colagrossi, Landrini (2003), Numerical simulation of interfacial flows by SPH, J. Comput. Phys. 191.
