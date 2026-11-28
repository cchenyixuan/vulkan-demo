| 检查（任务书 3.7） | 结果 | 记录 |
|---|---|---|
| 1. SPIR-V 与 fad3dde 逐字节相同 | 原有着色器源和编译脚本与 fad3dde 没有差别（`git diff fad3dde` 只有新的 `fluid_relax.comp`、它的 .spv，和 MANIFEST 里新模块的两行、一段注释、核对行）；fad3dde 提交的 113 个模块与本检出逐字节相同，在 fad3dde 的检出（`../vulkan-demo-wall-crossing-r8base`）里重编译的 113 个也逐字节相同；新模块 1 个（`fluid_relax.comp.spv`，sha256 c4f3a75d…）；MANIFEST 核对 114 个、全新编译 114 / 114、0 个问题。远端：部署后 114 个与本机逐字节相同（R8.0） | `logs/general_geometry/round8/regression/spirv.json`、`compile_base.out`、`manifest_check.out` |
| 2. 点阵填充的算例逐位相同 | fad3dde 里全部 55 个点阵壁面的点阵填充算例，各用 fad3dde 的代码和本轮的代码加载：990 个数组逐字节相同 | `lattice_{base,new}.npz`、`fill_compare.out` |
| 3. 第六、七轮的贴体算例（补洞、并列容差写成当时的值）逐位相同 | 36 个贴体算例：第六轮的写 `hole_fill: false` + `tie_tolerance: 0`，第七轮的写 `tie_tolerance: 0`，对 fad3dde 的代码（第六轮的同样写 `hole_fill: false`）：648 个数组逐字节相同。再按本轮默认（并列容差 1e−6）原样加载：648 个也全部相同（R8.1） | `fitted_{base,new}.npz`、`fill_compare.out`、`fitted_default_{base,new}.npz`、`fill_defaults_compare.out`（临时算例在 `switch_cases/`） |
| 4. 旧写法的盒子逐位相同 | 宿主：两个旧写法的盒子算例（2-D 250²、3-D N = 50）加载器的 30 个数组逐字节相同；GPU：冻结状态 n250、n50_3d，fad3dde（`../vulkan-demo-wall-crossing-r8base`）与本构建五个输出逐位相同，各自重复也逐位相同 | `box_compare.out`、`frozen.out`、`tables/regression_frozen.md` |
| 5. 本轮所有新算例的覆盖检查 | 15 个冻结状态（`box_run.py`，t ≈ 1；N = 100 的四个在 4,000 步、t = 0.24）：本轮全部新算例（松弛的静水 4 个、方腔 2 个、Taylor–Couette 2 个、3-D 立方体 2 个、3-D Taylor–Couette 1 个，N = 100 立方体的点阵、贴体、flush、松弛 4 个）。拆分和只跑近壁管线各 3 次都写全基准的行（0 行漏掉，基准 5,694–349,742 行），各次逐位相同；整个冻结评估 2 次逐位相同 | `tables/regression_coverage.md`、`regression_coverage_<状态>.md` |

记录都在 `logs/general_geometry/round8/regression/`（不进仓库）。另外：松弛的初始粒子在本机上逐位可重复（正六边形、N = 50 立方体各加载三次：0 号卡两次、1 号卡一次，`logs/general_geometry/round8/relax/determinism.out`）。
