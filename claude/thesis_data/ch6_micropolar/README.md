# 第六章（微极流）图件：crossing 壁面上的版本

求解器：分支 `v11-micropolar-crossing`（基于 tag `crossing-walls-base`）。本目录放这一章的图、画图脚本和图所用的数据。样式沿用旧稿图件包的 `style.py`（取自 `v10-showcase` 的 `data/micropolar/ch5_draft/style.py`）。算例、数字和发现的完整说明在 `claude/micropolar_chapter_report.md`。

## 约定

- 只用 matplotlib。图宽 150 mm，9 pt，衬线体加 Computer Modern 数学字体，不加标题，用 (a)(b) 分图号。
- 解析解和参考解用黑线（实线、虚线、点线）；运行结果用标记（空心 = 牛顿对照或 w_b = Ω，实心 = 微极、w_b = 0）。时间序列（图 03、12）例外：运行结果是彩色线，基准值是黑色空心标记。
- 有符号的场用以零为中心的 `RdBu_r`，量值用 `viridis`，等比例坐标，色标带标签。
- 场图上叠加等值线时：黑实线是参考解在色标刻度处的等值线，黄虚线是运行结果自己的，两者重合处显示为一条黑黄相间的线。
- 每张图一个脚本，从仓库根目录运行；图用到的数据另存在 `data/`，没有运行日志也能重画（运行日志在时脚本先刷新 `data/`）。
- 输出 `fig_<nn>_<name>.pdf`（矢量，场以 300 dpi 栅格嵌入）和 `.png`。
- `fields.py`：粒子场在任意点上的二次移动最小二乘拟合（值和梯度），图 06 用。

## 图件

| 编号 | 内容 | 类别 | 运行工具（`experiment/wall_crossing/`） |
|---|---|---|---|
| 01 | 同心圆筒：速度、与牛顿剖面的差、微转动对解析解；两种壁面条件 | 验证 | `micropolar_couette.py` |
| 02 | 方腔：中心线对有限差分解，微转动场 | 验证 | `micropolar_cavity.py` |
| 03 | 偶极子撞壁：能量、拟涡能对 Clercx & Bruneau；壁面涡量；主涡轨迹 | 验证 + 例子 | `micropolar_dipole.py` |
| 04 | 偶极子撞壁：四个时刻的涡量场，牛顿与两种微极流体；w − ω/2 | 例子 | `micropolar_dipole.py` |
| 06 | 偏心轴承：压力、流线、微转动场，谱解等值线叠加 | 例子 | `micropolar_eccentric.py` |
| 07 | 偏心轴承：控制圆上的压力和微转动；载荷、力矩随 m | 例子 | `micropolar_eccentric.py` |
| 08 | 三维同心球：剖开的三维视图，子午面上的 v_φ 和 w，径向函数 | 例子 | `micropolar_spherical_couette.py` |
| 09 | 效应图：力矩变化 D 随耦合数 N 和 m | 探索 | `micropolar_couette.py` |
| 10 | 微惯性：圆筒起动过程，Θ = ℓ²、10ℓ²、100ℓ² | 探索 | `micropolar_startup.py` |
| 11 | 壁面微转动条件 w_b = 0 与 w_b = Ω：轴承、同心球、三种几何的力矩变化 | 探索 | 上面三个工具 |
| 12 | 微惯性：撞壁过程，Θ = ℓ²/10、ℓ²、10ℓ² | 探索 | `micropolar_dipole.py` |

编号 05 空缺。m = g/(2ℓ)，g 为间隙；κ/μ = 3（图 09 另有 1 和 0.5），Θ = ℓ²（图 10、12 除外）。

### 图 01 同心圆筒

内筒转动、外筒静止，R₁ = 4g，R₂ = 5g，Re = 10。(a) 牛顿对照和 m = 2 的微极运行的 v_θ；(b) 两者之差，m = 2、5、10；(c) 同三个运行的微转动（两壁 w_b = 0）；(d) m = 5 时两种壁面条件。运行：`n200_newtonian`、`n200_l50`、`n200_l20`、`n200_l10`、`n100_l10`、`n100_l10_follow`。由剖面拟合得到的力矩对解析解 +0.13 % 到 +0.59 %（牛顿对照 +0.006 %）。

### 图 02 方腔

κ/μ = 3，ℓ = L/20，四壁 w = 0；Re = 1000（按 μ）；250² 个粒子。(a)(b) 中心线对有限差分解和 Marchi 等人 Re = 400 的基准；(c)(d) 两卡运行的 w 和 w − ½∇×v。三个中心线极值对参考解 +0.54 % / +0.69 % / +0.57 %；两卡与单卡的中心线差 ≤ 2.5e-4 U。

### 图 03、04 偶极子撞壁

Clercx & Bruneau (2006) 的正撞算例：方盒 [−W, W]²，Re = UW/ν∞ = 625，W/Δx = 1000（400 万粒子），微极 ℓ = W/100、W/50，初始 w = ω/2，壁面 w = 0。

- 图 03：(a) 动能、(b) 拟涡能随时间（细灰线是 W/Δx = 500 和 250 的对照；黑色方块和菱形是基准的谱方法值）；(c) 各运行壁面涡量最大时刻的壁面涡量沿壁分布；(d) 正的主涡的轨迹（圆点是 t = 0.6 和 1，方块是基准）。
- 图 04：行 1–3 是牛顿对照和两种微极流体的涡量，等值线 ±10、±30、±50、±90、±150、±250；行 4 是 ℓ = W/50 的 w − ω/2。四个时刻对应第一次撞壁、反弹、再次靠近、第二次撞壁。

关键数字见报告 3.1 节。牛顿对照跑了两次：第一次在 t = 0.675 时因远端机器重启中断（图 04 的四个时刻都在此之前），第二次跑到 t = 1；脚本优先用第二次的数据。

### 图 06、07 偏心轴承

外筒静止，轴颈偏心率 0.6、以 Ω 转动，Re = 1，g/Δx = 100；参考解是双极坐标下的谱解（`experiment/validation/micropolar_bearing_reference.py`）。

- 图 06（m = 5）：(a) 压力，单位 μ∞UR₁/g²；(b) 速度大小和流线（宽间隙一侧有回流区）；(c) 微转动；(d) w − ½∇×v，最窄间隙放大。
- 图 07：(a) 绕轴颈、位于最窄间隙一半处的圆上的压力：牛顿对照、m = 5、m = 2；(b) 同一圆上的微转动，m = 2、5、10；(c) 载荷（粗实线、圆点）和力矩（粗虚线、方块）相对牛顿流体的变化随 m；细线和空心标记是轴颈 w_b = Ω；灰色点划线是薄膜近似的载荷变化。

载荷对谱解 −2.5 % 到 −3.3 %（粘性算子的 0.973），力矩 ±0.3 % 以内；载荷变化 +38.6 % / +20.4 % / +10.8 %（谱解 +39.4 % / +21.4 % / +11.8 %）。这些运行用了 `V7_DELTA_DENSITY=1`（原因见报告 5.1 节）。

### 图 08 三维同心球

内球 R₁ 绕 z 转动，外球 R₂ = 2R₁ 静止，Re = 1，m = 2，188 万粒子；参考解是径向边值问题（`experiment/validation/micropolar_spherical_couette_reference.py`）。(a) 去掉一个卦限后的视图，剖面上的颜色是 |w|/Ω（色标同 (c)）；(b) 子午面上的 v_φ；(c) |w| 和微转动矢量的场线；(d) 径向函数 f、A、B（空心圆是牛顿对照的 f，点线是它的解析解）。力矩对参考解 −0.43 %（对照 −0.48 %），力矩变化 +15.0 %（参考 +14.9 %）。

### 图 09 效应图

D = T/T_N − 1 是内筒力矩相对牛顿流体（粘度 μ + κ/2）的增加量，全图用百分数。横轴是耦合强度（下轴耦合数 N = √(κ/(2μ+κ))，上轴同一个量写成 κ/μ），纵轴 m = g/(2ℓ) 是间隙与微极长度之比。

- (a) 颜色和白色等值线都是**解析解**的 D：右下角（耦合强、间隙只有几个 ℓ）微极效应大，左上角趋于牛顿流体。12 个符号只标出**运行所在的参数位置**，三列对应 κ/μ = 0.5、1、3（符号与 (b) 相同），四行对应 m = 1、2、5、10。
- (b) 沿 (a) 的三列比较：线是解析解，符号是运行算出的 D。符号落在线上即一致；12 个运行与解析解相差 D 的 +3.2 % 到 +5.7 %。

### 图 10、12 微惯性

- 图 10：同心圆筒（m = 5）从静止起动。(a) Θ = ℓ²、(b) Θ = 100ℓ² 时四个时刻的 w(r)；(c) 间隙中点的 w 随时间，三个 Θ，点线是稳态值。黑线是一维瞬态解。
- 图 12：撞壁（ℓ = W/50，W/Δx = 500）。(a) 拟涡能、(b) 壁面涡量最大值随时间。

### 图 11 壁面微转动条件

(a) 轴承（m = 5）：距轴颈 0.3 个最窄间隙的圆上的 w；(b) 同心球（m = 2）：A 和 B；(c) 力矩（T）和载荷（F）相对牛顿流体的变化：柱是参考解（灰 = w_b = 0，白 = w_b = Ω），标记是运行。同心球上差别最大：+15.0 % 对 +41.0 %。

## 重画

```
python claude/thesis_data/ch6_micropolar/fig_01_couette_profiles.py
python claude/thesis_data/ch6_micropolar/fig_02_cavity.py
python claude/thesis_data/ch6_micropolar/fig_03_dipole_measures.py
python claude/thesis_data/ch6_micropolar/fig_04_dipole_fields.py
python claude/thesis_data/ch6_micropolar/fig_06_bearing_fields.py
python claude/thesis_data/ch6_micropolar/fig_07_bearing_loads.py
python claude/thesis_data/ch6_micropolar/fig_08_spherical_couette.py
python claude/thesis_data/ch6_micropolar/fig_09_effect_map.py
python claude/thesis_data/ch6_micropolar/fig_10_micro_inertia.py
python claude/thesis_data/ch6_micropolar/fig_11_wall_condition.py
python claude/thesis_data/ch6_micropolar/fig_12_dipole_micro_inertia.py
```

从仓库根目录运行即可（脚本所在目录自动在导入路径上，`style.py` 再把仓库根目录加进去）。图 07、09、11 在刷新数据时要解参考解，各需一两分钟。
