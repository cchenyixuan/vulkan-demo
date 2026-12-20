# 第六章（微极流）图件：crossing 壁面上的版本

求解器：分支 `v11-micropolar-crossing`。本目录放这一章的图、画图脚本和图所用的数据。算例、数字和发现的完整说明在 `claude/micropolar_mechanism_report.md`（本轮：ε_h = 10⁻³h 的重跑和三项机理检验）和 `claude/micropolar_chapter_report.md`（上一轮）。上一轮的图和数据（ε_h = 0.05h）是 tag `ch6-eps005`。

## 约定

- 只用 matplotlib。图宽 150 mm，9 pt，衬线体加 Computer Modern 数学字体，不加标题，用 (a)(b) 分图号。
- 解析解和参考解用黑线（实线、虚线、点线）；运行结果用标记（空心 = 牛顿对照或 w_b = Ω，实心 = 微极、w_b = 0）。时间序列（图 03、12）例外：运行结果是彩色线，基准值是黑色空心标记。
- 有符号的场用以零为中心的 `RdBu_r`，量值用 `viridis`，等比例坐标，色标带标签。
- 场图上叠加等值线时：黑实线是参考解在色标刻度处的等值线，黄虚线是运行结果自己的，两者重合处显示为一条黑黄相间的线。
- 每张图在图内写明线和符号各是什么（"lines: …; symbols: the runs"）。
- 每张图一个脚本，从仓库根目录运行；图用到的数据另存在 `data/`，没有运行日志也能重画（运行日志在时脚本先刷新 `data/`）。线、符号和柱的数据存成 JSON；场（图 02、04、06、08）是网格上的数组，图 03、10 含整条剖面的时间序列，这几张图的数据存成压缩的 `.npz`。
- 输出 `fig_<nn>_<name>.pdf`（矢量，场以 300 dpi 栅格嵌入）和 `.png`。
- `fields.py`：粒子场在任意点上的二次移动最小二乘拟合（值和梯度），图 06 用。

## 记号（与论文一致）

| 量 | 记号 | 上一轮的记号 |
|---|---|---|
| 微惯性 | j | Θ |
| 拟涡能 | Z | Ω |
| 间隙与两倍微极长度之比 g/(2ℓ) | m_ℓ | m |
| 耦合数 √(κ/(2μ+κ)) | N_c | N |
| 牛顿对照的黏度 | μ + κ/2 | μ∞ |
| 能量 | E = K + S（动能加自旋能 S = Σ V j\|w\|²/2） | E = K |

样式模块 `style.py` 里对应的常量：`MICRO_INERTIA`、`ENSTROPHY`、`LENGTH_RATIO`、`COUPLING_NUMBER`、`NEWTONIAN_VISCOSITY`。

## 图件

| 编号 | 内容 | 类别 | 运行工具（`experiment/wall_crossing/`） |
|---|---|---|---|
| 01 | 同心圆筒：速度、与牛顿剖面的差、微转动对解析解；两种壁面条件 | 验证 | `micropolar_couette.py` |
| 02 | 方腔：中心线对有限差分解，微转动场 | 验证 | `micropolar_cavity.py` |
| 03 | 偶极子撞壁：能量 E = K + S、拟涡能 Z 对 Clercx & Bruneau；壁面涡量；主涡轨迹 | 验证 + 例子 | `micropolar_dipole.py` |
| 04 | 偶极子撞壁：四行 × 四个时刻（牛顿、微极、两者之差、w − ω/2） | 例子 | `micropolar_dipole.py` |
| 06 | 偏心轴承：压力场与谱解等值线，w − ω/2，圆上的压力，载荷和力矩随 m_ℓ（原图 06、07 合并） | 例子 | `micropolar_eccentric.py` |
| 08 | 三维同心球：剖开的三维视图，子午面上的 v_φ 和 w，径向函数 | 例子 | `micropolar_spherical_couette.py` |
| 09 | 效应图：力矩变化 D 随耦合数 N_c 和 m_ℓ | 探索 | `micropolar_couette.py` |
| 10 | 微惯性：圆筒起动过程，j = ℓ²、10ℓ²、100ℓ² | 探索 | `micropolar_startup.py` |
| 11 | 壁面微转动条件 w_b = 0 与 w_b = Ω：轴承、同心球、三种几何的力矩变化 | 探索 | 上面三个工具 |
| 12 | 微惯性与能量交换：撞壁过程，j = ℓ²/10、ℓ²、10ℓ²（Z、壁面涡量、S、X） | 机理 M3 | `micropolar_dipole.py` |
| 13 | 壁面微转动条件的一族 w_b = sA：r 的剖面、D(s)、功率与耗散的分解 | 机理 M1 | `micropolar_couette.py` |
| 14 | 停转：K(t)、S(t)，j = 100ℓ² 时芯部与壁面层的 X（起动与停转） | 机理 M2 | `micropolar_startup.py` |
| 15 | 偶极子的参数敏感度：拟涡能第一峰、壁面涡量、∫X 随 j/j*，两种初值；κ/μ 和 ℓ 的点 | 敏感度 A | `micropolar_dipole.py`、`micropolar_dipole_sensitivity.py` |
| 16 | "涡量仓库"（角色 II，c > 2ν）：粗分辨率的 Z(t)、P/Z、能量账、涡量场，对 W/Δx = 1000 的牛顿运行 | 敏感度 B | 同上 |
| 18 | 图 16 的运行用流函数比较：ψ 的偏差、主涡 ψ_max、主涡轨迹、流线叠画（编号 17 空缺，留给没有做的 Taylor–Green） | 敏感度 B | 同上 |

编号 05、07 空缺（07 并入 06；旧的 `fig_06_bearing_fields.*`、`fig_07_bearing_loads.*` 已删）。κ/μ = 3（图 09 另有 1 和 0.5），j = ℓ²（图 10、12、14 除外）。说明里要求的"图 03 加一个 X 的面板"放在了图 12：三个 j 的运行是 W/Δx = 500 的那一组，与图 12 是同一批数据，图 03 画的是 W/Δx = 1000 的另一组。

### 图 01 同心圆筒

内筒转动、外筒静止，R₁ = 4g，R₂ = 5g，Re = 10。线是闭式解，符号是运行。(a) 牛顿对照和 m_ℓ = 2 的微极运行的 v_θ；(b) 两者之差，m_ℓ = 2、5、10；(c) 同三个运行的微转动（两壁 w_b = 0）；(d) m_ℓ = 5 时两种壁面条件。运行：`n200_newtonian`、`n200_l50`、`n200_l20`、`n200_l10`、`n100_l10`、`n100_l10_follow`。由剖面拟合得到的力矩对闭式解 +0.07 % 到 +0.22 %（牛顿对照 +0.01 %）。

**同心圆筒 κ/μ = 3 的全部分箱剖面（只有数据，没有图）：** `data/couette_profiles_kappa3.json`（`couette_profiles.py`），16 个运行：m_ℓ = g/(2ℓ) ∈ {1, 2, 5, 10} × N = g/Δx ∈ {50, 100, 200} 的十二个两壁 w_b = 0 的运行（`n<N>_l<ℓ/Δx>`；ℓ/Δx 不是整数时小数点写成 p：`n050_l12p5` 是 12.5，`n050_l02p5` 是 2.5）、`n100_l10_follow`、三个牛顿对照 `n050_newtonian`、`n100_newtonian`、`n200_newtonian`。每个运行的键：`parameters`（工具的参数：`resolution` = N、`length_over_spacing`、`half_gap_over_length` = m_ℓ、`kind`、`micro_rotation`、`spacing`、`length`、`omega`、`timestep`、`viscosity` = (μ+κ)/ρ、`coupling` = κ/ρ、`viscosity_rotation` = γ/ρ、`micro_inertia`、`inner_wall_spin`、`outer_wall_spin`、`epsilon_squared_factor`、`density_storage` 等）、`particles`、`time`（结束时刻）、`edges`（分箱的边，米；两筒之间每个粒子间距一个箱）、`radius`、`velocity`（v_θ）、`spin`（w）、`count`、`torque_fit_deviation`。`radius`、`velocity`、`spin` 是每个箱里的粒子在最后十分之一时间的各次采样上的平均，`count` 是这些采样的粒子数之和。牛顿对照的 `spin` 全是 0。内筒半径 0.8、外筒 1.0、内筒线速度 1、密度 1000。

### 图 02 方腔

κ/μ = 3，ℓ = L/20，四壁 w = 0；Re = 400（按 μ+κ/2）；250² 个粒子。(a)(b) 中心线对有限差分解和 Marchi 等人 Re = 400 的基准；(c)(d) 两卡运行的 w 和 w − ½∇×v。三个中心线极值对参考解 −0.41 % / −0.56 % / −0.20 %（对照 −0.56 % / −0.74 % / −0.49 %），中心线的 rms 差 7–8e-4 U。

**1000² 的数据（2026-12-18，只有数据，没有图）：** `data/fig_02_cavity_n1000.json`，键与 `fig_02_cavity.json` 相同（`coordinate`；`runs` 里的 `mp_n1000`、`newtonian_n1000`，各有 `u`、`v`、`spin_vertical`、`spin_horizontal`，是判据满足前最后 2.5 L/U 的平均；`reference` 里的 `newtonian_far`、`micropolar` 取加密后参照解的 1024² 网格；`state_time`；`cut` 是两卡的分界）。场每个数组一个文件（放在一起有 15 MB）：`data/fig_02_cavity_fields_n1000_spin.npz`、`_u.npz`、`_v.npz`（运行在 1000² 网格格心上的 w L/U、u/U、v/U，取样办法同 `fig_02_cavity_fields.npz`），`_reference_spin.npz`（参照 1024² 的节点值）。脚本 `fig_02_cavity_n1000_data.py`；运行见 `claude/micropolar_mechanism_report.md` 第 11 节。三个中心线极值对加密后的参照：微极 −0.165 % / −0.139 % / −0.052 %，对照 −0.270 % / −0.246 % / −0.149 %。

### 图 03、04 偶极子撞壁

Clercx & Bruneau (2006) 的正撞算例：方盒 [−W, W]²，Re = UW/((μ+κ/2)/ρ) = 625，W/Δx = 1000（400 万粒子），微极 ℓ = W/100、W/50，初始 w = ω/2，壁面 w = 0。

- 图 03：(a) 能量 E = K + S、(b) 拟涡能 Z 随时间（细灰线是 W/Δx = 500 和 250 的对照；黑色方块和菱形是基准的谱方法值，基准是牛顿流体，只有动能）；(c) 各运行壁面涡量最大时刻的壁面涡量沿壁分布；(d) 正的主涡的轨迹（圆点是 t = 0.6 和 1，方块是基准）。微极运行从 w = ω/2 起步，所以 E(0) = 2 + S(0)（ℓ = W/50 时 S(0) = 0.08）。对照对基准：两个拟涡能极大 −0.31 %、−0.56 %，三个时刻的能量 −0.2 % 到 −0.3 %，t = 1 的主涡位置相差 0.002 W。微极流体：第一峰 −13.6 %（ℓ = W/100）、−15.8 %（ℓ = W/50），没有第二次极大，壁面涡量 −25 %。
- 图 04：第 1 行牛顿对照的涡量，第 2 行微极（ℓ = W/50）的涡量，等值线 ±10、±30、±50、±90、±150、±250；第 3 行两者之差；第 4 行微极运行的 w − ω/2。四个时刻对应第一次撞壁、反弹、再次靠近、第二次撞壁。

**全过程的涡量快照（2026-12-20，只有数据，没有图）：** `control_n1000` 和 `mp_l50_n1000` 从 tU/W = 0 到 1 每 0.025 一个（41 个时刻），窗口 x ∈ [−0.3, 1] W、y ∈ [0, 0.7] W（上半部分），2 × 2 个节点平均（650 × 350），float16。一个运行放一个文件会超过 5 MB，所以按时间分成连续的几份：`data/dipole_evolution_control_n1000_part1.npz` … `_part4.npz`、`data/dipole_evolution_mp_l50_n1000_part1.npz` … `_part9.npz`，每份都有 `time`、`x`、`y`、`vorticity`（[时间, x, y]，ωW/U），微极还有 `departure`（(w − ω/2)W/U）。读法：`fig_04_dipole_fields.load_evolution(run)` 把几份按时间接起来。t = 0 两个运行都没存，用 `micropolar_dipole.analytic_fields` 在同样的节点上生成，`departure` 取 0。生成：`python claude/thesis_data/ch6_micropolar/fig_04_dipole_fields.py evolution`（同时写 `data/dipole_evolution_checks.json`：每个时刻窗口外拟涡能的份额、反对称误差、与 `fig_04_dipole_fields.npz` 的比较）。检查结果见 `claude/micropolar_mechanism_report.md` 第 12 节。

**左侧补导出（2026-12-20）：** 同样的运行、时刻、量和格式，窗口 x ∈ [−1, −0.3)、y ∈ [0, 0.7]（350 × 350）：`data/dipole_evolution_left_control_n1000_part1.npz`、`_part2.npz`，`data/dipole_evolution_left_mp_l50_n1000_part1.npz` … `_part4.npz`。左块最后一列 x = −0.301 与上面窗口的第一列 x = −0.299 相邻，不重叠。`fig_04_dipole_fields.load_evolution_full(run)` 把两块拼成整个盒宽 x ∈ [−1, 1]（1000 × 350 个点，`vorticity` 形状 [41, 1000, 350]）。生成：`python claude/thesis_data/ch6_micropolar/fig_04_dipole_fields.py evolution-left`（检查写在 `data/dipole_evolution_left_checks.json`）。检查结果见报告第 13 节。

**更强的耦合 κ/μ = 10（2026-12-20，只有数据）：** 新运行 `mp_l50_k10_n1000`（κ/μ = 10，其余同 `mp_l50_n1000`：ℓ = W/50，j = ℓ²，壁面 w = 0，w(0) = ω/2；两张卡算的），同样 41 个时刻、整个盒宽、同样格式：`data/dipole_evolution_mp_l50_k10_n1000_part1.npz` … `_part9.npz`（x ∈ [−0.3, 1]）和 `data/dipole_evolution_left_mp_l50_k10_n1000_part1.npz` … `_part4.npz`（x ∈ [−1, −0.3)），`load_evolution_full("mp_l50_k10_n1000")` 拼起来；检查 `data/dipole_evolution_mp_l50_k10_n1000_checks.json`。生成：`python claude/thesis_data/ch6_micropolar/fig_04_dipole_fields.py evolution-run mp_l50_k10_n1000 mp_l50_k10_n1000_k2`。第一个拟涡能峰比对照低 20.4 %（κ/μ = 3 是 15.8 %），壁面最大涡量低 31.1 %（25.0 %）。见报告第 14 节。

**可见差异，W/Δx = 1000 的两个运行（2026-12-20 晚，只有数据）：** `mp_l10_j01_n1000`（ℓ = W/10，j = 0.1ℓ²，κ/μ = 3，壁面 w = 0，w(0) = ω/2）和 `newt_mk_n1000`（黏度 μ + κ 的牛顿流体，Re = 390.625），都是两张卡算的，同样 41 个时刻、整个盒宽、同样格式：`data/dipole_evolution_mp_l10_j01_n1000_part1.npz` … `_part9.npz` 和 `data/dipole_evolution_left_mp_l10_j01_n1000_part1.npz` … `_part4.npz`；`data/dipole_evolution_newt_mk_n1000_part1.npz` … `_part4.npz` 和 `data/dipole_evolution_left_newt_mk_n1000_part1.npz`、`_part2.npz`（牛顿运行只有 `vorticity`）。`load_evolution_full("mp_l10_j01_n1000")`、`load_evolution_full("newt_mk_n1000")` 拼起来；检查 `data/dipole_evolution_<run>_checks.json`。生成：`python claude/thesis_data/ch6_micropolar/fig_04_dipole_fields.py evolution-run <run> <run>_k2`。第一个拟涡能峰比对照低 37.4 %、47.8 %，壁面最大涡量低 40.3 %、47.6 %。见报告 15.5 节。

**可见差异的速览图（2026-12-20 晚，只是速览）：** `quicklook_visible_<run>.png`，版式同论文图 6.15（12 个时刻，x/W ∈ [−1, 1]、|y|/W ≤ 0.7，上半 `control_n500`，下半是该运行的上半反射变号，±150 U/W 饱和）。W/Δx = 500 的八个运行：`mp_l20_n500`、`mp_l10_n500`、`mp_l5_n500`（j = ℓ²）、`mp_l10_j01_n500`、`mp_l5_j01_n500`（j = 0.1ℓ²）、`mp_l10_j10_n500`（j = 10ℓ²）、`mp_l10_k10_n500`（κ/μ = 10）、`newt_mk_n500`（黏度 μ + κ 的牛顿流体）。生成：`python -m experiment.wall_crossing.micropolar_dipole_visible quicklook <run> ...`；量的表 `claude/micropolar_crossing/dipole_visible.json`。选去算 W/Δx = 1000 的是 `mp_l10_j01`：`quicklook_visible_mp_l10_j01_n1000.png`、`quicklook_visible_newt_mk_n1000.png`（上半 `control_n1000`）。见报告第 15 节。

**能量数据（2026-12-20 晚，用户追加）：** `data/dipole_visible_energy_series_<run>.npz`（每个样本的 K、S、X、Φ_N、Φ_r、Φ_γ、Σ|ω|²，全盒 / 3ℓ 壁面层 / 内部 / 固定 0.06 W 层，和从 0 起的积分 `cumulative_<项>`）；`data/dipole_visible_energy_maps_<run>[_part<k>].npz`（12 个速览时刻、上半方盒、0.004 W 网格的能量密度：kinetic、spin、exchange、dissipation_rotation、dissipation_gradient、dissipation_newtonian，float16 [时刻, x, y]；读 `micropolar_dipole_visible.load_energy_maps`）；检查 `data/dipole_visible_energy_checks.json`；速览图 `quicklook_visible_energy_series_n500.png`、`quicklook_visible_energy_series_n1000.png`、`quicklook_visible_energy_maps_<run>.png`。生成：`python -m experiment.wall_crossing.micropolar_dipole_visible energy <run> ...`（`--series-only` 只出序列）、`energy-figure 500|1000 <run> ...`、`energy-maps <run> ...`。见报告 15.5、15.8 节。

**中间黏度的牛顿对照（2026-12-20 晚，只有数据和速览图）：** `newt_re500_n1000`（牛顿流体，Re = 500，ν = 1.25 (μ + κ/2)，对比 `mp_l50_n1000`），其余设置同 `control_n1000`，两张卡算的。场的导出与 `newt_mk_n1000` 同格式（41 个时刻、整个盒宽、只有 `vorticity`）：`data/dipole_evolution_newt_re500_n1000_part1.npz` … `_part4.npz` 和 `data/dipole_evolution_left_newt_re500_n1000_part1.npz`、`_part2.npz`，`load_evolution_full("newt_re500_n1000")` 拼起来；检查 `data/dipole_evolution_newt_re500_n1000_checks.json`。速览图 `quicklook_visible_newt_re500_n1000.png`（上半 `control_n1000`）、`quicklook_pair_newt_re500_n1000.png`（上半 `mp_l50_n1000`；`quicklook <run> --pair`）。能量 `data/dipole_visible_energy_series_newt_re500_n1000.npz`、`data/dipole_visible_energy_maps_newt_re500_n1000.npz`。第一个拟涡能峰比对照低 24.8 %（`mp_l50_n1000` 15.8 %），壁面最大涡量低 24.6 %（25.0 %）。`newt_re450_n1000`（Re = 450，ν = 1.389 (μ + κ/2)，对比 `mp_l10_j01_n1000`）同样：`data/dipole_evolution_{,left_}newt_re450_n1000_part<k>.npz`（6 个文件）、`_checks.json`，`load_evolution_full("newt_re450_n1000")`，速览图 `quicklook_visible_newt_re450_n1000.png`、`quicklook_pair_newt_re450_n1000.png`（上半 `mp_l10_j01_n1000`），能量 `data/dipole_visible_energy_{series,maps}_newt_re450_n1000.npz`；第一个拟涡能峰低 35.3 %（`mp_l10_j01_n1000` 37.4 %），壁面最大涡量低 34.7 %（40.3 %）。见报告第 16 节。

### 图 06 偏心轴承

外筒静止，轴颈偏心率 0.6、以 Ω 转动，Re = 1，g/Δx = 100；参考解是双极坐标下的谱解（`experiment/validation/micropolar_bearing_reference.py`）。(a) m_ℓ = 5 的压力（去掉平均值，单位 (μ+κ/2)UR₁/g²），黑线是谱解的等值线，黄虚线是运行自己的；(b) 同一运行的 w − ½∇×v，最窄间隙放大；(c) 绕轴颈、位于最窄间隙一半处的圆上的压力：牛顿对照、m_ℓ = 5、m_ℓ = 2，线是谱解，符号是运行；(d) 载荷（实线、圆点）和力矩（虚线、方块）相对牛顿流体的变化随 m_ℓ；细线和空心符号是轴颈 w_b = Ω；灰色点划线是薄膜近似的载荷变化。载荷对谱解 −0.57 % 到 −0.70 %，力矩 ±0.25 % 以内；载荷变化 +39.3 % / +21.4 % / +11.8 %（谱解 +39.4 % / +21.4 % / +11.8 %）。

### 图 08 三维同心球

内球 R₁ 绕 z 转动，外球 R₂ = 2R₁ 静止，Re = 1，m_ℓ = 2，188 万粒子；参考解是径向边值问题（`experiment/validation/micropolar_spherical_couette_reference.py`）。(a) 去掉一个卦限后的视图，剖面上的颜色是 |w|/Ω（色标同 (c)）；(b) 子午面上的 v_φ；(c) |w| 和微转动矢量的场线；(d) 径向函数 f、A、B：线是径向问题的解（点线是牛顿解），符号是运行（空心圆是牛顿对照的 f）。力矩对参考解 −0.47 %（对照 −0.52 %），力矩变化 +14.99 %（参考 +14.93 %）。

### 图 09 效应图

D = T/T_N − 1 是内筒力矩相对牛顿流体（黏度 μ + κ/2）的增加量，全图用百分数。横轴是耦合强度（下轴耦合数 N_c = √(κ/(2μ+κ))，上轴同一个量写成 κ/μ），纵轴 m_ℓ = g/(2ℓ) 是间隙与微极长度之比。

- (a) 颜色和白色等值线都是**解析解**的 D：右下角（耦合强、间隙只有几个 ℓ）微极效应大，左上角趋于牛顿流体。12 个符号只标出**运行所在的参数位置**，三列对应 κ/μ = 0.5、1、3（符号与 (b) 相同），四行对应 m_ℓ = 1、2、5、10。
- (b) 沿 (a) 的三列比较：线是解析解，符号是运行算出的 D。符号落在线上即一致；12 个运行与解析解相差 D 的 +1.3 % 到 +4.7 %。

### 图 10、14 微惯性（同心圆筒）

- 图 10：m_ℓ = 5 的圆筒从静止起动。(a) j = ℓ²、(b) j = 100ℓ² 时四个时刻的 w(r)；(c) 间隙中点的 w 随时间，三个 j，点线是稳态值。黑线是一维径向的含时解，符号是运行。
- 图 14（M2）：同一流动先到定常，t = 0 时内筒停转。(a) K(t)/K(0)：三个 j 和牛顿对照，纵轴对数；(b) 自旋能 S(t)/K(0)；(c) j = 100ℓ² 时微转动交给流动的功率 X = κΣV(w − ω/2)·ω，分芯部和壁面层（离任一壁 2ℓ 以内），空心是起动、实心是停转。(c) 的纵轴在 ±0.002 之间是线性的，之外是对数的（X 跨三个量级，并且在停转的芯部变号）。读法：停转后约 0.9 g/U，芯部的 X 由负转正（自旋把能量还给流动），壁面层始终为负；(a) 里 j = 100ℓ² 的长尾就是这部分还回的能量。但降到 e⁻²、e⁻⁴、e⁻⁶ 的时间，三个 j 都比对照短。

### 图 11 壁面微转动条件

(a) 轴承（m_ℓ = 5）：距轴颈 0.3 个最窄间隙的圆上的 w；(b) 同心球（m_ℓ = 2）：A 和 B；(c) 力矩（T）和载荷（F）相对牛顿流体的变化：柱是参考解（灰 = w_b = 0，白 = w_b = Ω），标记是运行。同心球上差别最大：+15.0 % 对 +40.9 %。

### 图 12 偶极子：微惯性与能量交换（M3）

ℓ = W/50，W/Δx = 500，j = ℓ²/10、ℓ²、10ℓ² 和牛顿对照。(a) 拟涡能 Z(t)；(b) 壁面涡量的最大值随时间；(c) 自旋能 S(t)，纵轴对数；(d) X(t)：实线是内部，虚线是壁面层（离任一壁 3ℓ 以内），颜色与 (c) 相同。这张图没有外部参照，每条线都是运行。读法：(d) 里壁面层的三条虚线几乎重合（撞壁时的负峰），内部的实线随 j 由负变正；所以 j 越大，偶极子到达壁面时越强，(a) 里第一峰的降幅越小（−19.9 % / −15.4 % / −7.4 %）。j = 10ℓ² 还给流动的能量来自初始条件 w = ω/2 带入的自旋能（(c) 里紫线的起点 0.8，是动能的 40 %）。

### 图 13 壁面微转动条件的一族（M1）

图 01 的圆筒（m_ℓ = 5），两壁都取 w_b = sA，A = −ΩR₁²/(R₂² − R₁²) 是牛顿解的半涡量，s = 0、1、2。

- (a) r = w − ω/2 在间隙里的分布：线是闭式解，符号是运行（运行的 w 和求解器自己的 ∇×v）。s = 1 时处处为零（流动就是牛顿流动）；s = 0 与 s = 2 大小相同、符号相反。
- (b) 力矩变化 D 随 s：黑线是闭式解的直线 D(s) = (1 − s)D(0)，符号是运行（剖面拟合的扭矩除以牛顿对照的）。s = 2 时 D = −D(0)，阻力下降。
- (c) 闭式解的功率账，画成与牛顿流动的差（占牛顿功率 P_N 的百分数）：壁面输入的两项（壁面力的力矩做的功、壁面力偶做的功）和流体耗散的两项（Φ_N、Φ_r + Φ_γ）。每个 s 的前两根柱之和等于后两根柱之和。s = 0：壁面力多做 5.19 %，全部被多出的耗散吃掉。s = 2：壁面力少做 5.19 %（阻力下降），但两壁要通过力偶输入 10.38 %，耗散与 s = 0 相同。s = 1：四项都是零。

### 图 15 偶极子的参数敏感度（敏感度一轮，A）

W/Δx = 500，Re = 625，变化都相对牛顿对照。横轴 j/j*，j* = γ/(μ+κ/2) 是 w = ½ω 恰好满足方程的微惯性（κ/μ = 3 时 1.5ℓ²）。实心圆连线：ℓ = W/50、κ/μ = 3、w(0) = ½ω，j = ℓ²/10 到 1000ℓ²；空心圆：同样的流体，w(0) = 0；方块：κ/μ = 10、1 和 0.5（j = ℓ²；κ/μ = 10 是 2026-12-20 补的 `mp_l50_k10_n500`，j/j* = 0.55）；三角：ℓ = W/25（j = ℓ²）。(a) 拟涡能第一峰的变化；(b) 壁面最大涡量的变化；(c) 交换 X 从 0 积到第一峰：大的实心符号是内部，小的空心符号是壁面层。每个点是一个运行，没有外部参照。

读法：w(0) = ½ω 的一支随 j 增大而变弱，j/j* ≳ 50 后饱和在 −5 %（第一峰）和 −16.5 %（壁面涡量）；内部的 ∫X 在 j* 处由负变正，壁面层的不随 j 变。w(0) = 0 的一支反向：j 越大越接近黏度为 μ+κ 的牛顿流体（−47 %）。大 j 时两支相差 42 个百分点，结果由初值决定；j = ℓ² 时也差 10 个百分点。κ/μ 的三个点（3、1、0.5）的第一峰降幅与 N_c² 成正比（−15.4 %、−8.9 %、−5.1 %）；ℓ = W/25 与 W/50 只差 1.3 个百分点。

### 图 16 "涡量仓库"（敏感度一轮，B）

照 Bender 等（IEEE TVCG 25 (2019) 2284）的做法，把微极项的系数取到容许范围之外（c > 2ν，牛顿极限的黏度 ν − c/2 为零或负），ξ = 0，w(0) = 0，加在粗分辨率（W/Δx = 250）的偶极子运行上，与 W/Δx = 1000 的牛顿运行（参照）比较。这里 ν 是牛顿运行的黏度，c = κ/ρ，τ = j/(2c)。运行 1：c = 2ν、τ = 10 W/U（按 Z(t) 的偏差最接近参照的一个）；运行 2：c = 5ν、τ = 10 W/U；运行 3：Bender 的数 c = 0.05 UW、j = 2W²，保留黏度 ν。

- (a) Z(t)。黑线是参照，灰色虚线是 W/Δx = 250 的牛顿运行。
- (b) P/Z（palinstrophy 除以拟涡能，量的是涡量梯度的陡度），同样的线。
- (c) 到 t = W/U 的能量账，每个运行四根柱：E(0) − E(1)；黏性损失 ν∫ΣV|ω|²dt（同样的涡量在黏度 ν 的牛顿流体里耗掉的量）；仓库的净注入，向下画；数值耗散。E(0) − E(1) = 黏性损失 − 净注入 + 数值耗散。横轴的 N 250 是牛顿运行，1、2、3 同 (a)。
- (d) tU/W = 0.35 和 0.65 的涡量，上半域 [0.5W, W] × [0, 0.5W]：参照、牛顿 250、运行 1、运行 3。

读法：运行 1 与牛顿 250 几乎重合（Z 偏差的均方根 3.68 % 对 3.48 %），没有更接近参照；仓库再强就过头，运行 3 的第一峰 +4.6 %、第二峰 +36.8 %。仓库的作用是随时间增长的黏度削减，第二峰的抬升总是第一峰的约 3 倍，而粗分辨率的亏损集中在第一峰（−7.9 % 对 −2.7 %）。(b) 里撞壁时 P/Z 的亏损（−32 %）三个运行都没有补上。(c) 里净注入已经是数值耗散的 1.8 倍（运行 1）到 13 倍（运行 3）。(d) 的运行 3 在 t = 0.65 主涡更紧、更强，旁边的负涡更强：这是黏度变小以后的流动，不是参照的流动。

数据：`data/fig_16_dipole_role2.json`（线和柱）、`data/fig_16_dipole_role2_fields.npz`（八个场，float16）。

**free 壁面的版本（2026-12-17）。** 图里的角色 II 运行是在 free 壁面加入之前算的（壁面以 w_b = 0 进入 c∇×w）。同样的运行用 `physics.micropolar.wall_micro_rotation: free` 重算后，原脚本加 `--wall free` 画出 `fig_16_dipole_role2_free.{pdf,png}`，数据 `data/fig_16_dipole_role2_free.json`、`data/fig_16_dipole_role2_free_fields.npz`。格式和键与原文件相同：键仍是 12-12 的运行名，JSON 里多 `wall_micro_rotation` 和 `labels`（键 → 实际的运行名 `<原名>_free_n250`）。原图和原数据没有动。三个运行没有换；数字和新旧并排的表见 `claude/micropolar_sensitivity_report.md` 第 8 节（先看 8.2：同一设置重复运行的差别）。

### 图 18 "涡量仓库"：用流函数比较（敏感度一轮，B，追加）

图 16 的运行，换成流函数 ψ 来比。ψ 由涡量快照解 ∇²ψ = −ω 得到，四壁上 ψ = 0（u = ∂ψ/∂y，v = −∂ψ/∂x）；不同分辨率的 ψ 都平均到 W/Δx = 250 的网格上。运行 1、2、3 与图 16 相同；灰色点线是 W/Δx = 500 的牛顿运行，灰色虚线是 W/Δx = 250 的。

- (a) ψ 对参照（W/Δx = 1000 的牛顿运行）的相对 L2 偏差随时间，纵轴对数。
- (b) 主涡的 ψ_max（上半域 ψ 的最大值）相对参照的偏差。
- (c) 主涡中心（ψ 最大值的位置）从 tU/W = 0.3 到 1 的轨迹，圆点是 t = 1。
- (d) tU/W = 0.65 和 1 的流线，窗口 [0.45W, W] × [0, 0.55W]。黑线是参照，彩线是运行：牛顿 250、运行 1（最接近参照）、运行 3（Bender 的数）。各面板的等值线取同一组值（±0.005、±0.02、±0.05，然后每 0.05 一条），负值画虚线。

读法：(d) 的第一列，牛顿 250 的流线压在参照上，粗分辨率在大尺度流动上没有可见的差别；第三列，Bender 的数的主涡更紧、流线更密、位置偏移。(a) 里撞壁之前（t < 0.37）带仓库的运行偏差略小（补上了偶极子到壁的滞后），撞壁之后都比牛顿 250 大并且继续增长。(b) 里主涡的 ψ_max 在 t = 1 高出 6 %（运行 1、2）和 26 %（运行 3），牛顿 250 是 +1.2 %。回流区的个数（ψ 的极值个数）这几个运行都与参照相同，最多 8 个。

数据：`data/fig_18_dipole_role2_stream.json`（线）、`data/fig_18_dipole_role2_stream_fields.npz`（八个 ψ 场，W/Δx = 250 的网格）。

**free 壁面的版本（2026-12-17）。** 同图 16：原脚本加 `--wall free` 画出 `fig_18_dipole_role2_stream_free.{pdf,png}`，数据 `data/fig_18_dipole_role2_stream_free.json`、`data/fig_18_dipole_role2_stream_free_fields.npz`，格式和键与原文件相同（JSON 多 `wall_micro_rotation` 和 `labels`）。三条牛顿的线（1000、500、250）与原图相同，没有重算。

### κ 扫描的速览图和场数据（2026-12-16 一轮，不是定稿图）

固定 ν = (μ+κ)/ρ = 0.0016 UW（Re′ = 625），只加大 s = κ/(μ+κ) = 0.25、0.5、0.75、1。两条牛顿基准：上基准黏度 ν（第 6 章已有的 `control_n500` / `control_n1000`），下基准黏度 ν(1 − s/2)。系列 A：γ = 0、w(0) = 0、j = 2(κ/ρ)τ，τ = 0.001、0.1、1 W/U，壁面用新的 build variant（`wall_micro_rotation: free`）；系列 B：j = 6×10⁻⁴ W²、γ = (μ+κ/2) j、w(0) = ½ω、壁面无自旋。表 `claude/micropolar_crossing/dipole_share.json`，说明在 `claude/micropolar_mechanism_report.md` 第 9 节。

- `quicklook_dipole_share_enstrophy.{pdf,png}`：Z(t)，每个 s 一个面板（W/Δx = 500），纵轴对数。黑实线上基准，黑虚线下基准，彩线是系列 A 的三个 τ 和系列 B。
- `quicklook_dipole_share_counts.{pdf,png}`：随 s 的变化（W/Δx = 500）。(a) 闭合流线区域最多的个数（ψ 的极值，超过初始最大 |ψ| 的 0.2 %，t ≥ 0.2）；(b) 平滑后 |ω| 的局部极大最多的个数（5 % 阈值，σ = 0.012 W）；(c) Z 的第二个极大；(d) 壁面最大涡量。黑横线是上基准，空心方块是下基准。叉号是 W/Δx = 1000 的运行（同一系列的颜色，下基准是黑色，画在 s 右边 0.035 处），点线是 W/Δx = 1000 的上基准。2026-12-17 起 W/Δx = 1000 上四个 s 都有系列 A（τ = 0.001）和系列 B 的叉号；个数相同的叉号会重叠（例如 (a) 里 s = 1 的系列 A 和系列 B 都是 12），数以 `claude/micropolar_crossing/dipole_share.json` 为准。

场数据 `data/dipole_share_<运行名>_fields.npz`，s = 0.75 的五个运行（上基准 `control_n<N>`、下基准 `share_low_s075_n<N>`、系列 A 的 `share_a_s075_tau0001_n<N>` 和 `share_a_s075_tau1_n<N>`、系列 B 的 `share_b_s075_n<N>`），N = 500 和 1000 各一套，每个文件：

| 键 | 形状 | 内容 |
|---|---|---|
| `time` | [5] | tU/W = 0.35、0.45、0.55、0.65、1 |
| `vorticity` | [5, 300, 300] | 涡量，图 04 的窗口 [0.4W, W] × [0, 0.6W]，W/Δx = 500 的结点（N = 1000 的场 2×2 平均到同一网格），下标 [时刻, x, y] |
| `x_vorticity`、`y_vorticity` | [300] | 结点坐标（W） |
| `spin_departure` | [5, 300, 300] | w − ½ω，同一窗口（只有微极运行有） |
| `stream_function` | [5, 250, 250] | 流函数 ψ（∇²ψ = −ω，四壁 ψ = 0），象限 [0, W] × [0, W]，图 18 的网格 W/Δx = 250 |
| `x_stream`、`y_stream` | [250] | 结点坐标（W） |

## 重画

```
python claude/thesis_data/ch6_micropolar/fig_01_couette_profiles.py
python claude/thesis_data/ch6_micropolar/fig_02_cavity.py
python claude/thesis_data/ch6_micropolar/fig_02_cavity_n1000_data.py   # 1000² 方腔的数据，不画图
python claude/thesis_data/ch6_micropolar/fig_03_dipole_measures.py
python claude/thesis_data/ch6_micropolar/fig_04_dipole_fields.py
python claude/thesis_data/ch6_micropolar/fig_06_bearing.py
python claude/thesis_data/ch6_micropolar/fig_08_spherical_couette.py
python claude/thesis_data/ch6_micropolar/fig_09_effect_map.py
python claude/thesis_data/ch6_micropolar/fig_10_micro_inertia.py
python claude/thesis_data/ch6_micropolar/fig_11_wall_condition.py
python claude/thesis_data/ch6_micropolar/fig_12_dipole_micro_inertia.py
python claude/thesis_data/ch6_micropolar/fig_13_wall_family.py
python claude/thesis_data/ch6_micropolar/fig_14_spin_down.py
python claude/thesis_data/ch6_micropolar/fig_15_dipole_sensitivity.py
python claude/thesis_data/ch6_micropolar/fig_16_dipole_role2.py
python claude/thesis_data/ch6_micropolar/fig_18_dipole_role2_stream.py
python claude/thesis_data/ch6_micropolar/fig_16_dipole_role2.py --wall free          # free 壁面的版本 -> fig_16_dipole_role2_free
python claude/thesis_data/ch6_micropolar/fig_18_dipole_role2_stream.py --wall free   # -> fig_18_dipole_role2_stream_free
python claude/thesis_data/ch6_micropolar/quicklook_dipole_share.py      # κ 扫描的速览图；场数据已有的不重写，--refresh 全部重写
```

从仓库根目录运行即可（脚本所在目录自动在导入路径上，`style.py` 再把仓库根目录加进去）。图 06、09、11、14 在刷新数据时要解参考解，各需一两分钟。
