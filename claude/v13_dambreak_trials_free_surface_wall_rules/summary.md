| configuration | card(s) | valid runs | time (s) | steps/s | lost fluid particles | utilisation card 0 / card 1 (%) | power (W) | SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|
| one_card | gpu0 | 3 of 3 | 931.8 ± 0.7 | 12.40 ± 0.01 | 496 - 611 | 100 / - | 599 / - | 2891 / - |
| one_card | gpu1 | 3 of 3 | 926.3 ± 0.2 | 12.47 ± 0.00 | 462 - 537 | - / 100 | - / 599 | - / 2858 |
| two_static | gpu01 | 3 of 3 | 603.1 ± 0.2 | 19.16 ± 0.01 | 491 - 567 | 71 / 100 | 398 / 597 | 2928 / 2879 |
| two_balanced | gpu01 | 3 of 3 | 525.2 ± 0.3 | 22.00 ± 0.01 | 481 - 541 | 98 / 99 | 546 / 588 | 2899 / 2878 |

Speed-up and efficiency, trial by trial (reference = the mean over both cards of the one-card runs of the same trial, run at the same time; eta = speed-up / 2; eta_min uses the slower card):

| configuration | trials | speed-up | eta | eta_min | speed-up per trial |
|---|---|---|---|---|---|
| two_static | 3 | 1.541 ± 0.001 | 0.770 ± 0.000 | 0.773 | 1.540, 1.541, 1.541 |
| two_balanced | 3 | 1.769 ± 0.001 | 0.885 ± 0.000 | 0.887 | 1.769, 1.770, 1.768 |

Balancing: trial 1: 17 moves, cut 23 -> 44, 0 particles beyond the end wall at the end; trial 2: 17 moves, cut 23 -> 44, 0 particles beyond the end wall at the end; trial 3: 17 moves, cut 23 -> 44, 0 particles beyond the end wall at the end
