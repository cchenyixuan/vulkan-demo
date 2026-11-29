| 几何 | 最小流体夹角 | 在哪 | 触发（< 85°） | 应触发 | 对 |
|---|---|---|---|---|---|
| `hydrostatic_2d_triangle` | 60.0° | side0 / side1 | 是 | 是 | 是 |
| `hydrostatic_2d_square30` | 90.0° | left / bottom | 否 | 否 | 是 |
| `hydrostatic_2d_hexagon` | 120.0° | face4 / face5 | 否 | 否 | 是 |
| `taylor_couette_3d` | 90.0° | inner / bottom | 否 | 否 | 是 |
| `cavity_2d_n250_rot30_walls` | 90.0° | left / bottom | 否 | — | 是 |
| `hydrostatic_2d_box_cylinder` | 90.0° | left / bottom | 否 | — | 是 |
| `hydrostatic_2d_circle` | — | — | 否 | — | 是 |
| `taylor_couette_2d_r20` | — | — | 否 | — | 是 |
| `cavity3d_n50_rot30_walls` | 90.0° | bottom / front | 否 | — | 是 |
| `hydrostatic_3d_sphere` | — | — | 否 | — | 是 |

`wall_geometry_v7.fluid_corner_angles`：每两个在 ∂Ω 上相交的图元，交点处 ϑ = π − arccos(n_a·n_b)（n 指向流体），3-D 沿交线取点（14³ 个网格点在交线上的最近点），取最小。任务书 5.4 要求的四个：正三角形触发，正方形（转 30°）、正六边形、圆柱加端板不触发；其余作参考。
