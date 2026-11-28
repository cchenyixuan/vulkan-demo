| 检查（任务书第 6 节） | 结果 | 记录 |
|---|---|---|
| 所有 SPIR-V 与 567e9cf 逐字节相同 | 本机重编译后 113 个模块的 sha256 与 567e9cf 提交的相同；远端 gg5 部署后 113 个与本机逐字节相同 | `logs/general_geometry/round5/regression/spv_{base,after}.sha`、`compile.out` |
| 新选项不用时，生成的粒子逐位相同 | 567e9cf 里全部 42 个点阵填充算例：加载器给出的初始粒子数组和壁面存储数组，共 756 个数组逐字节相同 | `logs/general_geometry/round5/regression/fill_{base,this}.npz`、`fill_compare.out` |
| 两种新组合的覆盖检查 | 壁面平行 + 流体切开、壁面切开 + 流体平行：拆分和只跑近壁管线各 3 次都写全基准的行（7,676 / 7,914），各次逐位相同；整个冻结评估 2 次逐位相同 | `regression_coverage_n250_wall_parallel_fluid_cut.md`、`regression_coverage_n250_wall_cut_fluid_parallel.md` |
