| configuration | card(s) | valid runs | time (s) | steps/s | lost fluid particles | utilisation card 0 / card 1 (%) | power (W) | SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|
| one_card | gpu0 | 3 of 3 | 908.7 ± 0.1 | 12.72 ± 0.00 | 1 - 84 | 100 / - | 599 / - | 2875 / - |
| one_card | gpu1 | 3 of 3 | 916.2 ± 0.5 | 12.61 ± 0.01 | 11 - 71 | - / 100 | - / 599 | - / 2846 |
| two_static | gpu01 | 3 of 3 | 593.8 ± 0.2 | 19.46 ± 0.01 | 4 - 62 | 69 / 100 | 413 / 599 | 2924 / 2865 |
| two_balanced | gpu01 | 3 of 3 | 513.1 ± 0.2 | 22.52 ± 0.01 | 19 - 29 | 98 / 99 | 572 / 594 | 2896 / 2871 |

Speed-up and efficiency, trial by trial (reference = the mean over both cards of the one-card runs of the same trial, run at the same time; eta = speed-up / 2; eta_min uses the slower card):

| configuration | trials | speed-up | eta | eta_min | speed-up per trial |
|---|---|---|---|---|---|
| two_static | 3 | 1.537 ± 0.001 | 0.768 ± 0.000 | 0.771 | 1.537, 1.537, 1.536 |
| two_balanced | 3 | 1.778 ± 0.001 | 0.889 ± 0.000 | 0.893 | 1.779, 1.778, 1.777 |

Balancing: trial 1: 17 moves, cut 23 -> 45, 0 particles beyond the end wall at the end; trial 2: 17 moves, cut 23 -> 45, 0 particles beyond the end wall at the end; trial 3: 17 moves, cut 23 -> 45, 0 particles beyond the end wall at the end
