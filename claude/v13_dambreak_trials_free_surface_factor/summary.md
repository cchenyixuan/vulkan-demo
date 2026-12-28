| configuration | card(s) | valid runs | time (s) | steps/s | lost fluid particles | utilisation card 0 / card 1 (%) | power (W) | SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|
| one_card | gpu0 | 3 of 3 | 898.6 ± 5.0 | 12.86 ± 0.07 | 1 - 3 | 100 / - | 599 / - | 2859 / - |
| one_card | gpu1 | 3 of 3 | 903.3 ± 0.2 | 12.79 ± 0.00 | 3 - 50 | - / 100 | - / 600 | - / 2827 |
| two_static | gpu01 | 3 of 3 | 585.5 ± 0.1 | 19.73 ± 0.00 | 0 - 0 | 69 / 100 | 412 / 598 | 2924 / 2853 |
| two_balanced | gpu01 | 3 of 3 | 507.2 ± 0.3 | 22.78 ± 0.01 | 1 - 2 | 97 / 99 | 569 / 594 | 2897 / 2858 |

Speed-up and efficiency, trial by trial (reference = the mean over both cards of the one-card runs of the same trial, run at the same time; eta = speed-up / 2; eta_min uses the slower card):

| configuration | trials | speed-up | eta | eta_min | speed-up per trial |
|---|---|---|---|---|---|
| two_static | 3 | 1.539 ± 0.004 | 0.769 ± 0.002 | 0.772 | 1.536, 1.536, 1.544 |
| two_balanced | 3 | 1.776 ± 0.005 | 0.888 ± 0.002 | 0.891 | 1.775, 1.772, 1.782 |

Balancing: trial 1: 17 moves, cut 23 -> 45, 0 particles beyond the end wall at the end; trial 2: 17 moves, cut 23 -> 45, 0 particles beyond the end wall at the end; trial 3: 17 moves, cut 23 -> 45, 0 particles beyond the end wall at the end
