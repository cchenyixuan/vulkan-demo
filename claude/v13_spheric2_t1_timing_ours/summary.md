| configuration | card(s) | valid runs | time (s) | steps/s | lost fluid particles | utilisation card 0 / card 1 (%) | power (W) | SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|
| one_card | gpu0 | 3 of 3 | 4622.5 ± 35.2 | 20.10 ± 0.15 | 5,341 - 5,744 | 99 / - | 596 / - | 2879 / - |
| one_card | gpu1 | 3 of 3 | 4611.7 ± 2.1 | 20.14 ± 0.01 | 5,782 - 6,199 | - / 99 | - / 597 | - / 2846 |
| two_static | gpu01 | 1 of 1 | 3790.1 ± 0.0 | 24.51 ± 0.00 | 6,007 - 6,007 | 43 / 98 | 230 / 594 | 2597 / 2870 |
| two_balanced_sparse | gpu01 | 3 of 3 | 2656.0 ± 11.8 | 34.98 ± 0.16 | 5,540 - 5,938 | 95 / 95 | 554 / 572 | 2893 / 2878 |

Speed-up and efficiency, trial by trial (reference = the mean over both cards of the one-card runs of the same trial, run at the same time; eta = speed-up / 2; eta_min uses the slower card):

| configuration | trials | speed-up | eta | eta_min | speed-up per trial |
|---|---|---|---|---|---|
| two_static | 1 | 1.221 ± 0.000 | 0.610 ± 0.000 | 0.612 | 1.221 |
| two_balanced_sparse | 3 | 1.738 ± 0.002 | 0.869 ± 0.001 | 0.872 | 1.737, 1.738, 1.740 |

Balancing: trial 1 two_balanced_sparse: 164 moves, cut 32 -> 90, 0 particles beyond the end wall at the end; trial 2 two_balanced_sparse: 164 moves, cut 32 -> 90, 1 particles beyond the end wall at the end; trial 3 two_balanced_sparse: 164 moves, cut 32 -> 90, 0 particles beyond the end wall at the end
