| configuration | card(s) | valid runs | time (s) | steps/s | lost fluid particles | utilisation card 0 / card 1 (%) | power (W) | SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|
| one_card | gpu0 | 3 of 3 | 4724.5 ± 0.5 | 19.66 ± 0.00 | 5,732 - 6,102 | 97 / - | 587 / - | 2883 / - |
| one_card | gpu1 | 3 of 3 | 4694.8 ± 3.3 | 19.79 ± 0.01 | 5,617 - 6,072 | - / 97 | - / 588 | - / 2849 |
| two_static | gpu01 | 3 of 3 | 3898.7 ± 2.6 | 23.83 ± 0.02 | 5,674 - 6,382 | 42 / 96 | 226 / 580 | 2612 / 2873 |
| two_balanced | gpu01 | 1 of 1 | 3083.6 ± 0.0 | 30.13 ± 0.00 | 5,811 - 5,811 | 82 / 82 | 490 / 502 | 2903 / 2888 |
| two_balanced_sparse | gpu01 | 3 of 3 | 2913.5 ± 1.2 | 31.88 ± 0.01 | 5,472 - 5,834 | 87 / 87 | 512 / 527 | 2900 / 2884 |

Speed-up and efficiency, trial by trial (reference = the mean over both cards of the one-card runs of the same trial, run at the same time; eta = speed-up / 2; eta_min uses the slower card):

| configuration | trials | speed-up | eta | eta_min | speed-up per trial |
|---|---|---|---|---|---|
| two_static | 3 | 1.208 ± 0.000 | 0.604 ± 0.000 | 0.606 | 1.208, 1.209, 1.208 |
| two_balanced | 1 | 1.528 ± 0.000 | 0.764 ± 0.000 | 0.766 | 1.528 |
| two_balanced_sparse | 3 | 1.616 ± 0.001 | 0.808 ± 0.000 | 0.811 | 1.617, 1.616, 1.617 |

Balancing: trial 1 two_balanced: 163 moves, cut 32 -> 89, 0 particles beyond the end wall at the end; trial 1 two_balanced_sparse: 165 moves, cut 32 -> 89, 0 particles beyond the end wall at the end; trial 2 two_balanced_sparse: 164 moves, cut 32 -> 90, 0 particles beyond the end wall at the end; trial 3 two_balanced_sparse: 161 moves, cut 32 -> 89, 0 particles beyond the end wall at the end
