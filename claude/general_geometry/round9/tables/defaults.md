| 算例 | 应选 | 选了 | wall_layout / hole_fill / fluid_fill / fluid_relax | 打印的一行 | 对 |
|---|---|---|---|---|---|
| `hydrostatic_2d_hexagon_default` | 规则 1 | 规则 1 | fitted / 开 / flush / on | `lattice_fill defaults (round 9): rule 1, 2-D, closed and full -> wall_layout fitted (rule 1), hole_fill on (rule 1), fluid_fill flush (rule 1), fluid_relax on (rule 1)` | 是 |
| `cavity3d_n50_rot30_walls_default` | 规则 2 | 规则 2 | fitted / 开 / flush / on | `lattice_fill defaults (round 9): rule 2, 3-D, closed and full, half-spaces only -> wall_layout fitted (rule 2), hole_fill on (rule 2), fluid_fill flush (rule 2), fluid_relax on (rule 2)` | 是 |
| `hydrostatic_3d_sphere_default` | 规则 2 | 规则 2 | fitted / 开 / flush / on | `lattice_fill defaults (round 9): rule 2, 3-D, closed and full, curved primitives only (as half-spaces only) -> wall_layout fitted (rule 2), hole_fill on (rule 2), fluid_fill flush (rule 2), fluid_relax on (rule 2)` | 是 |
| `taylor_couette_3d_default` | 规则 3 | 规则 3 | lattice / 开 / standoff / off | `lattice_fill defaults (round 9): rule 3, 3-D, closed and full, curved primitives and half-spaces together -> wall_layout lattice (rule 3), fluid_fill standoff (rule 3), fluid_relax off (rule 3); the lattice because the fitted layout is not verified on the edges where a curved surface meets a plane (round 8 lost a particle there: 3-D Taylor-Couette, claude/general_geometry_report.md R8.7)` | 是 |
| `hydrostatic_2d_hexagon_free_surface` | 规则 4 | 规则 4 | lattice / 开 / standoff / off | `lattice_fill defaults (round 9): rule 4, not closed inside the lattice fill's extent (a free surface or an open region) -> wall_layout lattice (rule 4), fluid_fill standoff (rule 4), fluid_relax off (rule 4) (the fluid comes within 0.002 of the extent; the settings as before round 9)` | 是 |
| `hydrostatic_2d_hexagon` | 不用规则（全写了） | 不用规则 | lattice / 开 / standoff / off | `lattice_fill: wall_layout lattice (case), fluid_fill standoff (case), fluid_relax off (case); the default rule not needed (every key written in the case)` | 是 |
| `taylor_couette_3d_fitted_flush_relax` | 不用规则（全写了） | 不用规则 | fitted / 开 / flush / on | `lattice_fill: wall_layout fitted (case), hole_fill on (default), fluid_fill flush (case), fluid_relax on (case); the default rule not needed (every key written in the case)` | 是 |

完整加载（`load_case_v7`，松弛在 `V7_FLUID_RELAX_DEVICE` 上做）；“选了”的值取自加载后的 numerics.wall_crossing.geometry，也就是填充真正用的。后两行是第一至八轮的算例（键都写了），打印“the default rule not needed”。

只写一部分键（解析 + 规则，不填充；以本表第一列的算例为底，把列出的键写进 lattice_fill）：

| 底 | 写的键 | 应选 | 选了 | wall_layout / hole_fill / fluid_fill / fluid_relax（来源） | 对 |
|---|---|---|---|---|---|
| `hydrostatic_2d_hexagon_default` | （无） | 规则 1 | 规则 1 | fitted（rule 1） / 开（rule 1） / flush（rule 1） / on（rule 1） | 是 |
| `hydrostatic_2d_hexagon_default` | wall_layout: lattice | 规则 1 | 规则 1 | lattice（case） / 开（rule 1） / standoff（rule 1, with wall_layout lattice） / off（rule 1, with fluid_fill standoff） | 是 |
| `hydrostatic_2d_hexagon_default` | fluid_fill: standoff | 规则 1 | 规则 1 | fitted（rule 1） / 开（rule 1） / standoff（case） / off（rule 1, with fluid_fill standoff） | 是 |
| `hydrostatic_2d_hexagon_default` | fluid_relax: off | 规则 1 | 规则 1 | fitted（rule 1） / 开（rule 1） / flush（rule 1） / off（case） | 是 |
| `hydrostatic_2d_hexagon_default` | fluid_relax: True | 规则 1 | 规则 1 | fitted（rule 1） / 开（rule 1） / flush（implied by fluid_relax on） / on（case） | 是 |
| `hydrostatic_2d_hexagon_default` | hole_fill: False | 规则 1 | 规则 1 | fitted（implied by hole_fill） / 关（case） / flush（rule 1） / on（rule 1） | 是 |
| `hydrostatic_2d_hexagon_default` | fluid_threshold: 0.5 | 规则 1 | 规则 1 | fitted（rule 1） / 开（rule 1） / standoff（implied by the DIAGNOSTIC fluid_threshold） / off（rule 1, with fluid_fill standoff） | 是 |
| `hydrostatic_2d_hexagon_default` | wall_lattice: {'rotation_degrees': 0.0} | 规则 1 | 规则 1 | lattice（implied by the DIAGNOSTIC wall_lattice） / 开（rule 1） / standoff（rule 1, with wall_layout lattice） / off（rule 1, with fluid_fill standoff） | 是 |
| `hydrostatic_2d_hexagon_default` | fluid_fill: standoff, fluid_relax: on | 报错 | — | 报错：lattice_fill.fluid_relax on: needs fluid_fill flush (the relaxation starts from the flush fluid) | 是 |
| `cavity3d_n50_rot30_walls_default` | （无） | 规则 2 | 规则 2 | fitted（rule 2） / 开（rule 2） / flush（rule 2） / on（rule 2） | 是 |
| `hydrostatic_3d_sphere_default` | （无） | 规则 2 | 规则 2 | fitted（rule 2） / 开（rule 2） / flush（rule 2） / on（rule 2） | 是 |
| `taylor_couette_3d_default` | （无） | 规则 3 | 规则 3 | lattice（rule 3） / 开（rule 3） / standoff（rule 3） / off（rule 3） | 是 |
| `taylor_couette_3d_default` | wall_layout: fitted | 规则 3 | 规则 3 | fitted（case） / 开（rule 3） / standoff（rule 3, with wall_layout fitted） / off（rule 3, with fluid_fill standoff） | 是 |
| `taylor_couette_3d_default` | tie_tolerance: 1e-06 | 规则 3 | 规则 3 | fitted（implied by tie_tolerance） / 开（rule 3） / standoff（rule 3, with wall_layout fitted） / off（rule 3, with fluid_fill standoff） | 是 |
| `taylor_couette_3d_default` | fluid_relax: on | 规则 3 | 规则 3 | lattice（rule 3） / 开（rule 3） / flush（implied by fluid_relax on） / on（case） | 是 |
| `taylor_couette_3d_default` | wall_layout: lattice, hole_fill: True | 报错 | — | 报错：lattice_fill.hole_fill: only with wall_layout fitted (the lattice's walls have no merge) | 是 |
| `hydrostatic_2d_hexagon_free_surface` | （无） | 规则 4 | 规则 4 | lattice（rule 4） / 开（rule 4） / standoff（rule 4） / off（rule 4） | 是 |
| `hydrostatic_2d_hexagon_free_surface` | wall_layout: fitted | 规则 4 | 规则 4 | fitted（case） / 开（rule 4） / standoff（rule 4, with wall_layout fitted） / off（rule 4, with fluid_fill standoff） | 是 |
| `hydrostatic_2d_hexagon` | （无） | 不用规则 | 不用规则 | lattice（case） / 开（default） / standoff（case） / off（case） | 是 |

来源：case = 算例写的；rule N = 规则第 N 行；implied by … = 由算例写的键带出（hole_fill / tie_tolerance → fitted，fluid_relax on → flush，诊断键 wall_lattice → lattice、fluid_threshold → standoff）；“rule N, with …”= 规则的那套只在它自己的壁面 / 填充下给 flush、松弛，算例改了壁面或填充时退回 standoff、off。
