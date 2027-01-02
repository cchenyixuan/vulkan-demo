| configuration | card(s) | valid runs | time (s) | steps/s | lost fluid particles | utilisation card 0 / card 1 (%) | power (W) | SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|
| one_card | gpu0 | 1 of 1 | 2001.6 ± 0.0 | 87.15 ± 0.00 | 418 - 418 | 98 / - | 598 / - | 2785 / - |
| one_card | gpu1 | 1 of 1 | 2006.9 ± 0.0 | 86.92 ± 0.00 | 48 - 48 | - / 98 | - / 600 | - / 2735 |
| two_balanced_sparse | gpu01 | 1 of 1 | 1126.8 ± 0.0 | 154.80 ± 0.00 | 0 - 0 | 92 / 93 | 572 / 576 | 2833 / 2812 |

Speed-up and efficiency, trial by trial (reference = the mean over both cards of the one-card runs of the same trial, run at the same time; eta = speed-up / 2; eta_min uses the slower card):

| configuration | trials | speed-up | eta | eta_min | speed-up per trial |
|---|---|---|---|---|---|
| two_balanced_sparse | 1 | 1.779 ± 0.000 | 0.889 ± 0.000 | 0.890 | 1.779 |
