| configuration | card(s) | valid runs | time (s) | steps/s | lost fluid particles | utilisation card 0 / card 1 (%) | power (W) | SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|
| one_card | gpu0 | 3 of 3 | 1986.9 ± 12.7 | 87.80 ± 0.56 | 0 - 418 | 98 / - | 599 / - | 2779 / - |
| one_card | gpu1 | 3 of 3 | 2005.0 ± 1.6 | 87.00 ± 0.07 | 48 - 116 | - / 98 | - / 600 | - / 2734 |
| two_balanced_sparse | gpu01 | 3 of 3 | 1118.8 ± 7.0 | 155.92 ± 0.97 | 0 - 63 | 92 / 92 | 574 / 578 | 2830 / 2809 |

Speed-up and efficiency, trial by trial (reference = the mean over both cards of the one-card runs of the same trial, run at the same time; eta = speed-up / 2; eta_min uses the slower card):

| configuration | trials | speed-up | eta | eta_min | speed-up per trial |
|---|---|---|---|---|---|
| two_balanced_sparse | 3 | 1.784 ± 0.005 | 0.892 ± 0.002 | 0.896 | 1.779, 1.786, 1.788 |
