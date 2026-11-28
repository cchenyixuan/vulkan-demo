| 检查（任务书 3.7） | 结果 | 记录 |
|---|---|---|
| 1. 所有 SPIR-V 与 bbb7587 逐字节相同 | 着色器源和编译脚本与 bbb7587 没有差别；113 个模块与 bbb7587 提交的文件逐字节相同，在 bbb7587 的检出（`../vulkan-demo-wall-crossing-r7base`）里重编译的 113 个也逐字节相同；MANIFEST 核对 0 个问题。远端没有用（R7.0） | `logs/general_geometry/round7/regression/spirv.json`、`compile_base.out`、`manifest_check.out` |
| 2. 新选项不用时生成的粒子逐位相同 | bbb7587 里全部 67 个点阵填充算例，各用 bbb7587 的代码和本轮的代码加载：54 个点阵壁面的算例 972 个数组逐字节相同；13 个贴体算例写上 `hole_fill: false` 后 234 个数组也全部相同；按本轮默认（补洞）时其中 10 个仍全部相同，正六边形、正三角形、3-D 圆柱的壁面多了补回的点（流体逐位相同，壁面的前面各行相同） | `fill_{base,new,nohole}.npz`、`fill_compare.out`（`hole_fill: false` 的临时算例在 `nohole_cases/`） |
| 3. 旧写法的盒子逐位相同 | 宿主：两个旧写法的盒子算例（2-D 250²、3-D N = 50）加载器的 30 个数组逐字节相同；GPU：冻结状态 n250、n50_3d，bbb7587（`../vulkan-demo-wall-crossing-r7base`）与本构建五个输出逐位相同，各自重复也逐位相同 | `box_compare.out`、`tables/regression_frozen.md` |
| 4. 本轮所有新算例的覆盖检查 | 28 个冻结状态（t ≈ 1，`box_run.py`）：本轮全部 25 个新算例（scaled、flush 的静水 8 个、方腔 4 个、Taylor–Couette 4 个、3-D 立方体 4 个、3-D Taylor–Couette 2 个，N = 70 的点阵、贴体、轴对齐 3 个）和补洞改了壁面的 3 个第六轮算例（正六边形、正三角形、3-D Taylor–Couette，用第六轮的状态）。拆分和只跑近壁管线各 3 次都写全基准的行（0 行漏掉，基准 5,505–162,700 行），各次逐位相同；整个冻结评估 2 次逐位相同 | `tables/regression_coverage.md`、`regression_coverage_<状态>.md` |

记录都在 `logs/general_geometry/round7/regression/`（不进仓库）。第 2 项最终代码（flush 改成 σ > 0、`mass_factor` 之后）又做了一次：1,206 个数组与本轮第一次（68bdf87）逐字节相同，其中 972 个点阵算例的数组与 bbb7587 相同（`fill_compare_final.out`）。
