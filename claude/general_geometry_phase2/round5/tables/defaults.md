| 壁面 | 运行 | \|v\| 均方根 / √(gH) | \|v\| 最大 / √(gH) |
|---|---|---|---|
| `fitted` + 补洞 + `flush` + 松弛（第一期默认，第八轮） | `hexagon_relax_r1` | 3.312e-04 | 9.389e-03 |
| `fitted` + 补洞 + `flush` + 松弛（第一期默认，第八轮） | `hexagon_relax_r2` | 2.064e-04 | 1.046e-02 |
| `fitted` + 补洞 + `flush` + 松弛（第一期默认，第八轮） | `hexagon_relax_r3` | 2.891e-04 | 9.319e-03 |
| `layered` + `round` + `structured` + `flush` + 松弛（第四轮） | `hexagon_structured_r1` | 2.365e-04 | 9.944e-03 |
| `layered` + `round` + `structured` + `flush` + 松弛（第四轮） | `hexagon_structured_r2` | 2.882e-04 | 9.973e-03 |
| `layered` + `round` + `structured` + `flush` + 松弛（第四轮） | `hexagon_structured_r3` | 2.686e-04 | 9.713e-03 |

| | `fitted` 中位数 | `structured` 中位数 | `structured` ÷ `fitted` | 线 | 判读 |
|---|---|---|---|---|---|
| 最大速度 | 9.389e-03 | 9.944e-03 | 1.059 | ≤ 1.2 | 满足 |
| 均方根速度 | 2.891e-04 | 2.686e-04 | 0.929 | ≤ 1（不比 `fitted` 大） | 满足 |

对点阵（第六轮，2 次的中位数 rms 3.161e-04、最大 4.895e-03）：`fitted` rms 0.91 倍、最大 1.92 倍；`structured` rms 0.85 倍、最大 2.03 倍。

**改默认**：判断标准“不比现在的默认差”= `structured` 的最大速度中位数不超过 `fitted` 的 1.2 倍，并且均方根中位数不比 `fitted` 大。量的定义：`hydrostatic.py` 的末 1/5 段（t = 8–10），均方根 = 各次采样的粒子 |v| 均方根的时间平均，最大 = 同段采样里的最大 |v|，以 √(gH) 为单位（H = 流体沿重力方向的范围）。
