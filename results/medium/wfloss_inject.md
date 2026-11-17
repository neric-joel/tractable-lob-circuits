# WFLoss robustness study: 1% bad ticks in the training returns

Run `v3-inject-seed0` (Sol job 1845415, `configs/medium_inject.yaml`, seed 0): 1% of the
training mid-price returns get ±10 training standard deviations added, in the SRNN's inputs
and targets and in the WEin's training pairs. Test data is clean FI-2010 (days 8-10), with
the usual masks. Rows use mean-imputed contexts. This run predates the separate
structure-search learning rate, which only affects the DSPN, so the DSPN-imputation rows of
the run are left out here.

## Forecast error of the next 16 mid-price returns (bps)

| Model | Masking | MSE | MAE | Median AE | MSE normal | MSE outlier | MAE y^k (x1e-4) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SRNN-MSE | 0% (Clean) | 3.5998 | 0.7641 | 0.1248 | 1.6374 | 12.1645 | 1.4733 |
| SRNN-WFLoss | 0% (Clean) | 3.5954 | 0.7558 | 0.1089 | 1.6337 | 12.1572 | 1.5200 |
| SRNN-MSE | 30% Random | 3.6126 | 0.7567 | 0.1136 | 1.6458 | 12.1965 | 1.5265 |
| SRNN-WFLoss | 30% Random | 3.6133 | 0.7554 | 0.1053 | 1.6460 | 12.1995 | 1.5940 |
| SRNN-MSE | 50% Random | 3.6166 | 0.7502 | 0.1052 | 1.6461 | 12.2168 | 1.5272 |
| SRNN-WFLoss | 50% Random | 3.6186 | 0.7506 | 0.0994 | 1.6480 | 12.2190 | 1.5953 |
| SRNN-MSE | 30% Burst | 3.6045 | 0.7506 | 0.1054 | 1.6385 | 12.1850 | 1.4654 |
| SRNN-WFLoss | 30% Burst | 3.6022 | 0.7468 | 0.0965 | 1.6367 | 12.1800 | 1.5236 |

## LLRS

| Model | Masking | AUROC tail (window) | AUROC tail (step) | AUROC outlier | Spearman(LLRS, \|err\|) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| SRNN-MSE | 0% (Clean) | 0.667 | 0.582 | 0.630 | 0.419 |
| SRNN-WFLoss | 0% (Clean) | 0.655 | 0.579 | 0.622 | 0.417 |
| SRNN-MSE | 30% Random | 0.639 | 0.558 | 0.585 | 0.323 |
| SRNN-WFLoss | 30% Random | 0.641 | 0.559 | 0.581 | 0.333 |
| SRNN-MSE | 50% Random | 0.609 | 0.538 | 0.571 | 0.257 |
| SRNN-WFLoss | 50% Random | 0.596 | 0.538 | 0.550 | 0.260 |

## Reading

With corrupted training data, WFLoss lowers the median absolute error by about 13% on clean
test windows (0.109 vs 0.125 bps) and the MAE by about 1%. Squared errors are within 0.1%.
The error of the smoothed FI-2010 targets y^k gets worse (1.52 vs 1.47 x 1e-4). WFLoss
therefore makes the forecaster less sensitive to bad ticks on typical windows, but it does
not improve the quantities that matter on the large moves. The single seed is a limitation.
