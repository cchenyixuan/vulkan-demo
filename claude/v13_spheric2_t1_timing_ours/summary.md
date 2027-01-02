| configuration | card(s) | valid runs | time (s) | steps/s | lost fluid particles | utilisation card 0 / card 1 (%) | power (W) | SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|
| one_card | gpu0 | 1 of 1 | 4641.6 ± 0.0 | 20.01 ± 0.00 | 5,341 - 5,341 | 99 / - | 596 / - | 2881 / - |
| one_card | gpu1 | 1 of 1 | 4611.2 ± 0.0 | 20.15 ± 0.00 | 6,199 - 6,199 | - / 99 | - / 597 | - / 2846 |
| two_static | gpu01 | 1 of 1 | 3790.1 ± 0.0 | 24.51 ± 0.00 | 6,007 - 6,007 | 43 / 98 | 230 / 594 | 2597 / 2870 |
| two_balanced_sparse | gpu01 | 1 of 1 | 2664.0 ± 0.0 | 34.87 ± 0.00 | 5,862 - 5,862 | 95 / 95 | 552 / 570 | 2893 / 2877 |

Speed-up and efficiency, trial by trial (reference = the mean over both cards of the one-card runs of the same trial, run at the same time; eta = speed-up / 2; eta_min uses the slower card):

| configuration | trials | speed-up | eta | eta_min | speed-up per trial |
|---|---|---|---|---|---|
| two_static | 1 | 1.221 ± 0.000 | 0.610 ± 0.000 | 0.612 | 1.221 |
| two_balanced_sparse | 1 | 1.737 ± 0.000 | 0.868 ± 0.000 | 0.871 | 1.737 |

Balancing: trial 1 two_balanced_sparse: 164 moves, cut 32 -> 90, 0 particles beyond the end wall at the end
