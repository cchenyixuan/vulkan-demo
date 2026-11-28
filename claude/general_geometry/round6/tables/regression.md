| 检查（任务书 3.5 节） | 结果 | 记录 |
|---|---|---|
| 所有 SPIR-V 与起点 737165b 逐字节相同 | 着色器源和编译脚本与 737165b 没有差别；在 737165b 的检出里重编译，113 个模块与本检出的逐字节相同；MANIFEST 核对 0 个问题；远端 gg6 部署后 113 个与本机逐字节相同 | `logs/general_geometry/round6/regression/spirv.json`、`compile_base.out` |
| `lattice` 时生成的粒子逐位相同 | 737165b 里全部 50 个点阵填充算例：加载器的初始粒子数组和壁面存储数组 900 个逐字节相同（7aa01ea 和最终代码各做一次） | `fill_base.npz`、`fill_new.npz`、`fill_final.npz`、`fill_compare.out`、`fill_compare_final.out` |
| 旧写法的盒子逐位相同 | 宿主：2-D 250²、3-D N = 50 两个旧写法盒子算例的加载器输出 30 个数组逐字节相同；GPU：冻结状态 n250、n50_3d，737165b 与本构建五个输出逐位相同 | `box_compare.out`、`regression_frozen.md` |
| 所有 `fitted` 算例的覆盖检查 | 13 个冻结状态：拆分和只跑近壁管线各 3 次都写全基准的行（0 漏），各次逐位相同；整个冻结评估 2 次逐位相同 | `regression_coverage.md`、`regression_coverage_<状态>.md` |
