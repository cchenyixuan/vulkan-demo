| configuration | card(s) | valid runs | time (s) | steps/s | lost fluid particles | utilisation card 0 / card 1 (%) | power (W) | SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|
| one_card | gpu0 | 3 of 3 | 772.3 ± 1.5 | 14.96 ± 0.03 | 2,305 - 2,323 | 100 / - | 599 / - | 2844 / - |
| one_card | gpu1 | 3 of 3 | 774.2 ± 1.3 | 14.92 ± 0.03 | 2,318 - 2,349 | - / 100 | - / 599 | - / 2818 |
| two_static | gpu01 | 3 of 3 | 482.3 ± 0.2 | 23.96 ± 0.01 | 2,300 - 2,324 | 77 / 100 | 454 / 599 | 2913 / 2837 |
| two_balanced | gpu01 | 3 of 3 | 431.5 ± 0.3 | 26.77 ± 0.02 | 1,991 - 2,033 | 99 / 98 | 589 / 590 | 2874 / 2856 |

Speed-up and efficiency, trial by trial (reference = the mean over both cards of the one-card runs of the same trial, run at the same time; eta = speed-up / 2; eta_min uses the slower card):

| configuration | trials | speed-up | eta | eta_min | speed-up per trial |
|---|---|---|---|---|---|
| two_static | 3 | 1.603 ± 0.001 | 0.802 ± 0.000 | 0.803 | 1.604, 1.602, 1.604 |
| two_balanced | 3 | 1.792 ± 0.002 | 0.896 ± 0.001 | 0.897 | 1.793, 1.790, 1.793 |

Balancing: trial 1: 17 moves, cut 23 -> 43, 361 particles beyond the end wall at the end; trial 2: 17 moves, cut 23 -> 43, 352 particles beyond the end wall at the end; trial 3: 17 moves, cut 23 -> 43, 353 particles beyond the end wall at the end
