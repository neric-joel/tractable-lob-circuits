# Joint MAP completion of missing ticks (test days 8-10)

Windows of 65 snapshots; anchored 10-level book (40 variables per slice). DSPN with K = 32; WEin over the STFT of the mid-price returns (75 complex coefficients). lambda = 1 chosen on validation windows under burst-50 by mid-price RMSE (bps): 0.0: 3.953, 0.25: 2.772, 1.0: 2.278, 4.0: 2.295, 16.0: 2.363, 64.0: 2.443.

All regimes use the same 2131 test windows. Training windows use anchors from a simulated burst-50 feed, so train and test anchors are equally stale. Errors on masked entries only: prices and mid in basis points from the anchor, volumes in log1p(v / median) units. Best error per regime in bold. The last column is the DSPN log-likelihood of the completed window, which the two-phase methods maximise; it is not an accuracy measure.

## burst-30 (missing 29.9% of entries, 2131 windows)

| Method | price RMSE | price MAE | mid RMSE | mid MAE | volume RMSE | volume MAE | objective: log p_DSPN / tick |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| mean imputation | 17.772 | 13.181 | 11.562 | 7.226 | 0.571 | 0.472 | -34.926 |
| forward fill | 9.283 | 4.815 | 5.785 | 3.011 | 0.423 | 0.246 | -23.478 |
| linear interpolation | **6.297** | **3.038** | 4.107 | 2.087 | **0.335** | **0.180** | -20.102 |
| DSPN smoothed conditional mean | 7.322 | 4.565 | 4.619 | 2.757 | 0.431 | 0.322 | -12.614 |
| two-phase: phase 1 (local MAP) | 7.425 | 4.644 | 4.688 | 2.821 | 0.431 | 0.322 | -12.600 |
| two-phase: phase 1 + 2 (DSPN) | 7.419 | 4.641 | 4.684 | 2.818 | 0.431 | 0.322 | -12.586 |
| two-phase: phase 1 + 2 (DSPN + WEin, lambda=1) | 7.350 | 4.583 | 3.462 | **1.695** | 0.431 | 0.322 | -12.688 |
| phase 2 from linear interpolation (lambda=1) | 7.327 | 4.628 | **3.216** | 1.739 | 0.431 | 0.322 | -12.977 |

## burst-50 (missing 50.0% of entries, 2131 windows)

| Method | price RMSE | price MAE | mid RMSE | mid MAE | volume RMSE | volume MAE | objective: log p_DSPN / tick |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| mean imputation | 17.670 | 13.285 | 11.005 | 7.196 | 0.572 | 0.473 | -39.628 |
| forward fill | 9.105 | 4.799 | 5.219 | 2.843 | 0.425 | 0.246 | -25.676 |
| linear interpolation | **6.165** | **3.009** | 3.640 | 1.935 | **0.338** | **0.181** | -20.741 |
| DSPN smoothed conditional mean | 7.133 | 4.567 | 3.992 | 2.659 | 0.433 | 0.323 | -8.740 |
| two-phase: phase 1 (local MAP) | 7.296 | 4.690 | 4.142 | 2.755 | 0.433 | 0.323 | -8.648 |
| two-phase: phase 1 + 2 (DSPN) | 7.291 | 4.687 | 4.143 | 2.755 | 0.433 | 0.323 | -8.633 |
| two-phase: phase 1 + 2 (DSPN + WEin, lambda=1) | 7.221 | 4.628 | **2.681** | **1.633** | 0.433 | 0.323 | -8.805 |
| phase 2 from linear interpolation (lambda=1) | 7.380 | 4.785 | 2.889 | 1.737 | 0.433 | 0.323 | -9.391 |

## burst-70 (missing 69.9% of entries, 2131 windows)

| Method | price RMSE | price MAE | mid RMSE | mid MAE | volume RMSE | volume MAE | objective: log p_DSPN / tick |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| mean imputation | 17.883 | 13.416 | 11.242 | 7.332 | 0.570 | 0.471 | -38.792 |
| forward fill | 9.207 | 4.841 | 5.247 | 2.776 | 0.421 | 0.245 | -27.305 |
| linear interpolation | **6.230** | **3.021** | 3.565 | 1.918 | **0.334** | **0.180** | -21.128 |
| DSPN smoothed conditional mean | 7.290 | 4.590 | 4.147 | 2.662 | 0.431 | 0.322 | -4.929 |
| two-phase: phase 1 (local MAP) | 7.635 | 4.854 | 4.447 | 2.865 | 0.432 | 0.323 | -4.705 |
| two-phase: phase 1 + 2 (DSPN) | 7.630 | 4.851 | 4.449 | 2.864 | 0.432 | 0.323 | -4.684 |
| two-phase: phase 1 + 2 (DSPN + WEin, lambda=1) | 7.554 | 4.785 | **2.912** | **1.689** | 0.432 | 0.323 | -4.934 |
| phase 2 from linear interpolation (lambda=1) | 7.709 | 4.973 | 3.020 | 1.798 | 0.431 | 0.322 | -5.551 |

## random-50 (missing 50.0% of entries, 2131 windows)

| Method | price RMSE | price MAE | mid RMSE | mid MAE | volume RMSE | volume MAE | objective: log p_DSPN / tick |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| mean imputation | 17.651 | 13.160 | 7.852 | 4.966 | 0.570 | 0.472 | -40.227 |
| forward fill | 5.356 | 1.991 | 1.966 | 0.740 | 0.295 | 0.128 | -20.469 |
| linear interpolation | **3.737** | **1.483** | **1.381** | **0.575** | **0.222** | **0.103** | -18.302 |
| DSPN smoothed conditional mean | 7.197 | 4.531 | 3.149 | 2.028 | 0.431 | 0.322 | -8.699 |
| two-phase: phase 1 (local MAP) | 7.442 | 4.690 | 3.255 | 2.103 | 0.432 | 0.323 | -8.614 |
| two-phase: phase 1 + 2 (DSPN) | 7.433 | 4.686 | 3.255 | 2.102 | 0.432 | 0.323 | -8.597 |
| two-phase: phase 1 + 2 (DSPN + WEin, lambda=1) | 7.333 | 4.556 | 1.846 | 0.971 | 0.432 | 0.323 | -8.984 |
| phase 2 from linear interpolation (lambda=1) | 7.088 | 4.483 | 1.753 | 0.956 | 0.431 | 0.322 | -9.061 |
