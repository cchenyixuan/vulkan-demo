| configuration | card(s) | valid runs | time (s) | steps/s | lost fluid particles | utilisation card 0 / card 1 (%) | power (W) | SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|
| one_card | gpu0 | 3 of 3 | 905.9 ± 0.6 | 12.75 ± 0.01 | 8 - 118 | 100 / - | 599 / - | 2882 / - |
| one_card | gpu1 | 3 of 3 | 912.6 ± 0.3 | 12.66 ± 0.00 | 25 - 99 | - / 100 | - / 599 | - / 2856 |
| two_static | gpu01 | 3 of 3 | 592.4 ± 0.2 | 19.50 ± 0.01 | 15 - 51 | 70 / 100 | 402 / 599 | 2927 / 2876 |
| two_balanced | gpu01 | 3 of 3 | 513.8 ± 0.3 | 22.49 ± 0.01 | 8 - 54 | 97 / 99 | 554 / 592 | 2900 / 2879 |

Speed-up and efficiency, trial by trial (reference = the mean over both cards of the one-card runs of the same trial, run at the same time; eta = speed-up / 2; eta_min uses the slower card):

| configuration | trials | speed-up | eta | eta_min | speed-up per trial |
|---|---|---|---|---|---|
| two_static | 3 | 1.535 ± 0.000 | 0.767 ± 0.000 | 0.770 | 1.535, 1.534, 1.535 |
| two_balanced | 3 | 1.770 ± 0.001 | 0.885 ± 0.001 | 0.888 | 1.769, 1.771, 1.769 |

Balancing: trial 1: 17 moves, cut 23 -> 44, 0 particles beyond the end wall at the end; trial 2: 17 moves, cut 23 -> 44, 0 particles beyond the end wall at the end; trial 3: 17 moves, cut 23 -> 44, 0 particles beyond the end wall at the end
