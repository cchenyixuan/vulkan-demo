# 三维顶盖驱动方腔（Re = 1000，交叉壁面）：论文 5.5.3 新图的数据

这里的数据由 `experiment/wall_crossing/ch5_cube.py` 生成，有三个子命令：`levels` 出各级的剖面和极值，`field` 出 N = 280 的中面流场，`finish` 出极值表、盒面值和各项检查。报告是 `claude/cube_thesis_data_report.md`。**只做了导出，没有跑任何算例。** 数据来自壁面存储报告第 15、16 节的逐级加密，求解器、着色器和默认设置都没有改。

## 来源和窗口

每一级用的都是 `claude/wall_store/thesis/table_levels.csv` 和 `extrema_convergence.csv` 的那个窗口，即报告 16.2 五级外推用的窗口。记录是用同一个函数（`cavity3d_round10_analysis.level_samples`）挑出来的，所以完全相同。下表里窗口写的是第一个和最后一个记录的时刻；报告 16.3 写的起点比这里早半个记录间隔（0.5），是同一批记录。

| N | 运行（`logs/wall_store/` 下，本机） | 窗口的规则 | 记录数 | 累计时间 t | 本级时间 |
|---|---|---|---|---|---|
| 100 | `round9/box_run/L100_long/tubes` | 长跑的平台，t ≥ 44 | 55 | 44.16–70.02 | 同左（从零起跑） |
| 140 | `round9/remote/box_run/L140/tubes`（远端拉回来的） | 结果窗口，本级时间 ≥ 12.46（末态已删，没有续跑） | 8 | 45.02–48.62 | 12.86–16.46 |
| 170 | `round9/remote/box_run/L170_cont/tubes`（远端拉回来的） | 续跑，本级时间 > 12.36 | 20 | 61.46–70.85 | 12.85–22.23 |
| 200 | `round9/box_run/L200_cont/tubes` | 续跑，本级时间 > 12.25 | 18 | 44.91–53.58 | 12.75–21.42 |
| 280 | `round10/box_run/L280/tubes` | 平稳判据满足时（`L280.stop`，本级时间 12.32）的最后 4 个单位 | 9 | 61.96–65.90 | 8.38–12.32 |

- 细管就是每个记录里三条中心线周围的流体粒子，记录大约每 0.5 一个。五级的细管都还在，没有缺。
- 壁粒子取自各级算例的 OBJ（`cases/cavity3d_re1000_n<N>/wall.obj`、`wall_top.obj`，不入库）。速度取材料的速度：静止壁为 0，顶盖为 (1, 0, 0)。
- **中面流场**来自 `round10/box_run/L280/final.npz`，是 N = 280 停下时的状态：第 598 000 步，t = 66.39，本级时间 12.81。它的流体速度、质量和密度与同一步的检查点 `checkpoints/c0000598000.npz` 逐位相同。**这是一个时刻的状态，不是时间平均。**

## 坐标系（mid，与现有材料相同）

- 位置 = (坐标 − 盒面)/L。L 是盒面间距，= 1 + dx（m），dx = 1/N。盒面在最外层流体粒子之外半个间距。
- 原点在一个角上，x、y、z ∈ [0, 1]。顶盖是 y = 1 的面，沿 +x 运动；z 是展向。
- 速度除以 U。
- 求解器坐标 x_s ∈ [−(1 + dx)/2, (1 + dx)/2]，与这里的关系是 x/L = x_s/L + 1/2。

## 插值

**剖面**与 `claude/wall_store/thesis/centreline_profiles.csv` 里 N = 280 的剖面用同一种方法（`cavity3d_round9.fine_profiles`）：
- 二次移动最小二乘：完整二次基，10 项；
- Wendland C4 核，支撑半径 h = 4 dx，权重 W(|p − x_j|/h)·V_j，V_j = m_j/ρ_j；
- 粒子是每个记录的细管流体粒子，加上离中心线 1.6 h 以内的壁粒子；
- 每个记录插一遍，再对窗口内的记录取平均。

点距是 dx/8，现有的 CSV 是 dx/2。在共同的点上，N = 280 的剖面与现有 CSV 的最大差是 5e-7 U，也就是 CSV 六位小数的舍入。

**中面流场**用分析工具的线性移动最小二乘：
- 基为 [1, Δx/h, Δy/h, Δz/h]，Wendland C4，支撑半径 h = 4 dx，权重同上；
- 粒子是 |z − L/2| ≤ h 的流体粒子和壁粒子：631 540 个流体粒子，93 960 个壁粒子；
- 插到 z = L/2 平面上的 401 × 401 个节点。

## 文件

- **`profiles/n<N>_u_on_vertical_line.csv`、`profiles/n<N>_v_on_horizontal_line.csv`**：每级两条线，都是时间平均。
  - u 取在竖直中心线 (x, z) = (1/2, 1/2) 上，v 取在水平中心线 (y, z) = (1/2, 1/2) 上。
  - 点距 dx/8，即 position = k/(8(N + 1))，从 0 到 1 共 8(N + 1) + 1 个点。
  - 列：`position`、`value`、`valid`。
  - **只采到最外层流体粒子为止**：离盒面不到半个间距，即 position < 1/(2(N + 1)) 或 > 1 − 1/(2(N + 1)) 的点，`valid = 0`，`value` 为空，不外推。
- **`box_face_values.csv`**：两条线在盒面上的值。竖线：y = 0 处 u = 0，顶盖 y = 1 处 u = 1；横线：x = 0、1 处 v = 0。
- **`extrema.csv`**：每级的 u_min、v_max、v_min。
  - `value`、`position`：报告 15.2 的直接拟合，把窗口里的记录合在一起拟合，是 `table_levels.csv` 背后的那套数。拟合用中心线 1.5 dx 以内的粒子，沿线是四次多项式，横向加 a、b、a²、b²、ab，在极值附近的窗口里做最小二乘。
  - `sem`、`position_sem`：同样的拟合逐个记录做一遍，取标准差 /√记录数。记录之间有相关，所以这个数可能偏小。
  - `uncertainty_pp`：`extrema_convergence.csv` 的不确定度（个百分点），即 N = 100 平台上 4 单位平均值的散布，除以 √(4 单位窗口数)。
  - `deviation_percent` = 100(|值|/|参照| − 1)，负的表示比参照弱。参照是 Albensoeder & Kuhlmann（2005）表 10。
  - 还给了参照的值和位置，以及窗口：记录数，第一个和最后一个记录的 t 和本级时间。
- **`reference_albensoeder_kuhlmann_2005.csv`**：原文表 5（竖线 u）和表 6（横线 v）的点，与 `centreline_profiles.csv` 里的相同，供 (a)、(b) 两栏画点用。
- **`field/midplane_n280.npz`**：压缩 npz，float32；`valid` 是 bool。
  - `x`、`y`：401 个节点的坐标（x/L、y/L），在 [0, 1] 上等距，含边界节点。
  - `u`、`v`、`w`、`speed`、`valid`：都是 401 × 401，**下标 [j, i] = (y_j, x_i)**，第一维是 y。`speed` = √(u² + v² + w²)/U。
  - `valid = False` 的节点离最近的盒面不到半个间距，就是外圈那一圈，共 1 600 个。这些节点上也有插值，但混进了壁粒子，不可靠：顶盖那一行的 u 平均只有 0.948。
  - 在中面上 w 很小，有效节点上在 −0.0036 到 0.0027 之间。

## 复现

```bash
OPENBLAS_NUM_THREADS=1 python -m experiment.wall_crossing.ch5_cube levels   # 约 2 分钟
OPENBLAS_NUM_THREADS=1 python -m experiment.wall_crossing.ch5_cube field    # 约 1 分钟，读 496 MB 的 final.npz
OPENBLAS_NUM_THREADS=1 python -m experiment.wall_crossing.ch5_cube finish
```

每级的全部数在 `logs/ch5_cube/levels/n<N>.json`，包括每个记录的拟合值和剖面的标准误；场的数在 `logs/ch5_cube/field.json`，检查在 `logs/ch5_cube/checks.json`。这些都在本机，不入库。
