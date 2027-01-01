# 壁面律（分支 `v13-wall-law`，不并入 `v13-dynamic-balance`）

2027-01-02。这个分支只多一个选项：`numerics.wall_slip: wall_function`。自由面配置（标签 `v13-free-surface-1`）里没有它，默认也不用它。

## 结论

- 它是报告 `claude/free_surface_dam_break.md` 第 8.10.6 节里试探过的壁面律，原样搬成一个构建变体。分支上新编出的 8 个模块与试探时用的模块逐字节相同，原有 90 个模块不变。
- SPHERIC test 2 上的结果在那一节：5 mm 上迎水面 P1 到 P3 与实测的差在 6 % 以内（自由滑移 +22 %、+13 %、−17 %），压力误差 8.92 %（自由滑移 10.47 %），水位误差 6.14 %（5.54 %）；10 mm 上两个误差量都更差（5.79 / 9.62 % 对 5.05 / 8.67 %）。按事先写的条件，它不进默认配置。
- 分支上 10 mm 跑完 6 s：362 s，丢 247 个粒子，没有溢出（试探时的三次丢 189 到 315 个）。

## 做法

无滑移的 adami 壁面里，流体与壁面的粘性对换一个粘性 ν_w：

- 壁面函数取 Werner 和 Wengle（1991）：y⁺ < 11.81 时 u⁺ = y⁺，以上 u⁺ = 8.3 y⁺^(1/7)。写成摩擦系数，C_f = 2 / Re_y（Re_y < 139.5）或 0.0493 Re_y^(−1/4)，Re_y = y u / ν。
- 取在第一层粒子的高度 y = Δx / 2，u 是粒子相对壁面的速度（全速度，没有只取切向分量）。
- 这些粘性对加在均匀来流上的壁面剪应力是 τ = 1.657 ρ ν_w u / Δx（三维、核半径 4Δx、四层壁面、ε² = 0.0025 h² 时的格点求和），所以 ν_w = C_f u Δx / (2 × 1.657)，不小于流体自己的粘性。
- 常数都是文献上的，没有拟合。

## 限制

- 只有三维、h = 4Δx、adami 壁面、四层壁面粒子时成立；别的情况加载器直接报错。常数 1.657 写在 `force.comp` 里，换核或换维数要重算。
- 排序副本和单遍的核没有这个构建。
- 没有做的：只取切向分量；二维；10 mm 上带摩擦后撞击尖峰变大、回流波更晚的原因。

## 文件

- `experiment/v13/shaders/force.comp`（`WALL_FUNCTION` 构建），`compile_shaders_v13.py`（4 个变体，连同运行时网格共 8 个模块），`utils/case_loader_v13.py`、`utils/case_v13.py`、`utils/simulator_v13.py`。
- 算例：`cases/dambreak3d_spheric2_dx10mm/case_wall_function_nu1e6.yaml`，`cases/dambreak3d_spheric2_dx5mm/case_wall_function_nu1e6.yaml`。
