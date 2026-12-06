rates-compare th553_c0_n250_crossing_default (offset 0.0) against th553_c0_n250_crossing_delta (offset 1000.0)
pair 1/2: 63001 particles; rate quantum (1 ULP of rho0 / dt) 2.035 / 0.000 kg/m^3/s
| wall distance / dx | particles | rate rms first | rate rms second | mean difference | rms difference | standard error of the mean |
|---|---|---|---|---|---|---|
| [0, 1) | 1000 | 56.8405 | 56.9334 | +0.0101 | 0.4863 | 0.0154 |
| [1, 2) | 992 | 31.6958 | 32.4503 | +0.0082 | 0.7943 | 0.0252 |
| [2, 3) | 984 | 16.1241 | 16.1215 | -0.0000 | 0.9550 | 0.0304 |
| [3, 5) | 1944 | 5.1989 | 4.9426 | -0.4982 | 0.7897 | 0.0139 |
| [5, inf) | 58081 | 0.1311 | 0.0981 | -0.0084 | 0.1082 | 0.0004 |

step 0 -> 1 from rho = 1000 for every fluid particle: default stored against float32(1000 + the delta record's increment); rate difference (default - delta) in kg/m^3/s, rounding quantum 2.035
| wall distance / dx | particles | equal bit for bit | mean difference | rms difference |
|---|---|---|---|---|
| [0, 1) | 1000 | 1.0000 | +0.0000 | 0.7357 |
| [1, 2) | 992 | 1.0000 | +0.0000 | 0.2905 |
| [2, 3) | 984 | 1.0000 | +0.0000 | 0.4937 |
| [3, 5) | 1944 | 1.0000 | -0.0000 | 0.5605 |
| [5, inf) | 58081 | 1.0000 | -0.0000 | 0.0046 |
