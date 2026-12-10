# 第六章（微极流）图件：crossing 壁面上的版本

求解器：分支 `v11-micropolar-crossing`（基于 tag `crossing-walls-base`）。本目录放这一章的图、画图脚本和图所用的数据。样式沿用旧稿图件包的 `style.py`（取自 `v10-showcase` 的 `data/micropolar/ch5_draft/style.py`）。

## 约定

- 只用 matplotlib。图宽 150 mm 或 72 mm，9 pt，衬线体加 Computer Modern 数学字体，不加标题，用 (a)(b) 分图号。
- 解析解和参考解用黑线（实线、虚线、点线）；运行结果用标记（空心 = 牛顿对照，实心 = 微极）。
- 有符号的场用以零为中心的 `RdBu_r`，量值用 `viridis`，等比例坐标，色标带标签。
- 每张图一个脚本，从仓库根目录运行；图用到的数据另存在 `data/`，没有运行日志也能重画。
- 输出 `fig_<nn>_<name>.pdf`（矢量，场以 300 dpi 栅格嵌入）和 `.png`。

## 图件

| 编号 | 内容 | 文件 | 数据来源 |
|---|---|---|---|
| 01 | 同心圆筒：速度和微转动剖面对解析解 | `fig_01_couette_profiles` | `micropolar_couette.py` 的运行，`data/fig_01_couette_profiles.json` |
| 02 | 方腔：中心线对有限差分参考解，微转动场 | `fig_02_cavity` | `micropolar_cavity.py` 的运行，`data/fig_02_cavity.json`、`data/fig_02_cavity_fields.npz` |

### 图 01 同心圆筒

内筒转动、外筒静止，R₁ = 4g，R₂ = 5g（g 为间隙），κ/μ = 3，Θ = ℓ²。m = g/(2ℓ)。

- (a) 牛顿对照和 m = 2 的微极运行的 v_θ，两者相差约 0.01U。
- (b) 这个差值本身，m = 2、5、10；黑线是解析解。
- (c) 同三个运行的微转动 w（两壁 w_b = 0）。
- (d) m = 5 时两种壁面条件：w_b = 0，和内筒上 w_b = Ω。

关键数字：由剖面拟合得到的扭矩对解析解偏差 +0.13 % 到 +0.57 %（牛顿对照 +0.006 %）；速度均方根误差 1.9e-4 到 6.2e-4 U。运行：`n200_newtonian`、`n100_l25`、`n200_l20`、`n200_l10`、`n100_l10`、`n100_l10_follow`。

### 图 02 方腔

κ/μ = 3，ℓ = L/20，Θ = ℓ²，四壁 w = 0；Re = 1000（按 μ），按 μ + κ/2 为 400；250² 个粒子。

- (a) 竖直中心线上的 u，(b) 水平中心线上的 v：三条黑线是有限差分解（微极、两个牛顿流体），方块是 Marchi 等人 Re = 400 的基准，标记是运行结果（牛顿对照、微极单卡、微极两卡）。
- (c) 微转动 w，(d) w 减去半涡量：颜色是两卡运行的末态；黑线是有限差分解在色标刻度处的等值线，黄色虚线是运行结果自己的等值线，两者重合处显示为一条黑黄相间的线。点线是两张卡的分界。

关键数字：三个中心线极值对参考解 +0.54 % / +0.69 % / +0.57 %（牛顿对照 −0.18 % / −0.17 % / −0.01 %）；两卡与单卡的中心线差 ≤ 2.5e-4 U。

## 重画

```
python claude/thesis_data/ch6_micropolar/fig_01_couette_profiles.py
python claude/thesis_data/ch6_micropolar/fig_02_cavity.py
```

运行日志在时脚本会先刷新 `data/` 里的数据，不在时直接用 `data/` 里的。
