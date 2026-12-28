| configuration | card(s) | valid runs | time (s) | steps/s | lost fluid particles | utilisation card 0 / card 1 (%) | power (W) | SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|
| one_card | gpu0 | 3 of 3 | 953.8 ± 1.5 | 12.11 ± 0.02 | 0 - 1 | 100 / - | 599 / - | 2865 / - |
| one_card | gpu1 | 3 of 3 | 960.5 ± 0.4 | 12.03 ± 0.01 | 0 - 3 | - / 100 | - / 599 | - / 2836 |
| two_static | gpu01 | 3 of 3 | 622.4 ± 0.4 | 18.56 ± 0.01 | 0 - 1 | 69 / 100 | 406 / 598 | 2925 / 2862 |
| two_balanced | gpu01 | 3 of 3 | 538.6 ± 0.1 | 21.45 ± 0.00 | 0 - 0 | 98 / 99 | 563 / 594 | 2899 / 2868 |

Speed-up and efficiency, trial by trial (reference = the mean over both cards of the one-card runs of the same trial, run at the same time; eta = speed-up / 2; eta_min uses the slower card):

| configuration | trials | speed-up | eta | eta_min | speed-up per trial |
|---|---|---|---|---|---|
| two_static | 3 | 1.538 ± 0.003 | 0.769 ± 0.001 | 0.772 | 1.541, 1.536, 1.537 |
| two_balanced | 3 | 1.777 ± 0.002 | 0.889 ± 0.001 | 0.892 | 1.780, 1.776, 1.776 |

Balancing: trial 1: 17 moves, cut 23 -> 45, 0 particles beyond the end wall at the end; trial 2: 17 moves, cut 23 -> 45, 0 particles beyond the end wall at the end; trial 3: 17 moves, cut 23 -> 45, 0 particles beyond the end wall at the end
