## Summary (project-plan layout)

| Model Architecture | Missing Data Strategy | Masking Level | Exact Marginal Log-Likelihood log P(X_O) | MAE (x 10^-4) | MREC AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Static PC | Exact marginalisation (missing leaves = 1) | 0% (Clean) | -0.97 (exact) | 1.1868 | 0.8944 |
| Static PC | Exact marginalisation (missing leaves = 1) | 10% Random | -2.44 (exact) | 1.1852 | 0.8945 |
| Static PC | Exact marginalisation (missing leaves = 1) | 30% Random | -5.04 (exact) | 1.1825 | 0.8948 |
| Static PC | Exact marginalisation (missing leaves = 1) | 30% Burst | -4.77 (exact) | 1.1808 | 0.8949 |
| GRU-GBN | Mean imputation (history) | 30% Random | -29.82 (imputed history) | 1.5899 | 0.8555 |
| GRU-GBN | Forward-fill (history) | 30% Random | -7.50 (imputed history) | 1.5185 | 0.8622 |
| Gaussian Naive Bayes | Mean imputation | 30% Random | -48.92 (imputed input) | 1.3687 | 0.8786 |
| Standard GRU | Forward-fill | 30% Burst | N/A (discriminative) | 1.2368 | 0.8903 |
| Unconditional (training) predictor | None needed (uses no features) | Any (identical in every regime) | N/A | 1.1681 | 0.8960 |

The unconditional reference and every other strategy are in the full table below.

## Baseline comparison

| Model | Missing-data strategy | Masking | Book entries missing | Inputs unknown | log P(X_O) (nats/sample) | Target NLL, 0.1 bp bins (nats/horizon) | MAE (x 10^-4) | MREC AUC | RMSE of E[y] (x 10^-4) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Unconditional (training) predictor | - | 0% (Clean) | 0.0% | 0.0% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 0% (Clean) | 0.0% | 0.0% | -0.97 | **2.0995** | 1.1868 | 0.8944 | 2.3735 |
| Gaussian Naive Bayes | Mean imputation | 0% (Clean) | 0.0% | 0.0% | -53.52 | 3.3428 | 1.4681 | 0.8691 | 2.5107 |
| Standard GRU | Mean imputation | 0% (Clean) | 0.0% | 0.0% | N/A | 3.4608 | 1.1864 | 0.8943 | **2.2977** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 0% (Clean) | 0.0% | 0.0% | -2.43 | 3.7647 | 1.4540 | 0.8678 | 2.3544 |
| Gaussian Naive Bayes | Forward-fill | 0% (Clean) | 0.0% | 0.0% | -53.52 | 3.3428 | 1.4681 | 0.8691 | 2.5107 |
| Standard GRU | Forward-fill | 0% (Clean) | 0.0% | 0.0% | N/A | 3.4608 | 1.1864 | 0.8943 | **2.2977** |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 0% (Clean) | 0.0% | 0.0% | -2.43 | 3.7647 | 1.4540 | 0.8678 | 2.3544 |
| Unconditional (training) predictor | - | 10% Random | 10.0% | 10.6% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 10% Random | 10.0% | 10.6% | -2.44 | **2.1069** | 1.1852 | 0.8945 | 2.3770 |
| Gaussian Naive Bayes | Mean imputation | 10% Random | 10.0% | 10.6% | -51.97 | 3.2612 | 1.4365 | 0.8721 | 2.5104 |
| Standard GRU | Mean imputation | 10% Random | 10.0% | 10.6% | N/A | 3.4782 | 1.2090 | 0.8925 | 2.3451 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Random | 10.0% | 10.6% | -14.12 | 3.7992 | 1.5108 | 0.8627 | 2.4107 |
| Gaussian Naive Bayes | Forward-fill | 10% Random | 10.0% | 10.6% | -53.61 | 3.3447 | 1.4810 | 0.8679 | 2.5360 |
| Standard GRU | Forward-fill | 10% Random | 10.0% | 10.6% | N/A | 3.4797 | 1.2098 | 0.8924 | **2.3434** |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Random | 10.0% | 10.6% | -4.26 | 3.7775 | 1.4765 | 0.8658 | 2.3901 |
| Unconditional (training) predictor | - | 20% Random | 20.0% | 21.0% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 20% Random | 20.0% | 21.0% | -3.76 | **2.1130** | 1.1835 | 0.8947 | **2.3812** |
| Gaussian Naive Bayes | Mean imputation | 20% Random | 20.0% | 21.0% | -50.43 | 3.1746 | 1.4039 | 0.8753 | 2.5080 |
| Standard GRU | Mean imputation | 20% Random | 20.0% | 21.0% | N/A | 3.4925 | 1.2273 | 0.8911 | 2.3838 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Random | 20.0% | 21.0% | -23.16 | 3.8287 | 1.5515 | 0.8590 | 2.4519 |
| Gaussian Naive Bayes | Forward-fill | 20% Random | 20.0% | 21.0% | -53.76 | 3.3464 | 1.4928 | 0.8669 | 2.5591 |
| Standard GRU | Forward-fill | 20% Random | 20.0% | 21.0% | N/A | 3.4966 | 1.2307 | 0.8908 | 2.3865 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Random | 20.0% | 21.0% | -5.91 | 3.7886 | 1.4957 | 0.8642 | 2.4238 |
| Unconditional (training) predictor | - | 30% Random | 30.0% | 31.1% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 30% Random | 30.0% | 31.1% | -5.04 | **2.1184** | 1.1825 | 0.8948 | **2.3846** |
| Gaussian Naive Bayes | Mean imputation | 30% Random | 30.0% | 31.1% | -48.92 | 3.0852 | 1.3687 | 0.8786 | 2.5029 |
| Standard GRU | Mean imputation | 30% Random | 30.0% | 31.1% | N/A | 3.5038 | 1.2420 | 0.8900 | 2.4193 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Random | 30.0% | 31.1% | -29.82 | 3.8619 | 1.5899 | 0.8555 | 2.4994 |
| Gaussian Naive Bayes | Forward-fill | 30% Random | 30.0% | 31.1% | -53.94 | 3.3448 | 1.5055 | 0.8659 | 2.5803 |
| Standard GRU | Forward-fill | 30% Random | 30.0% | 31.1% | N/A | 3.5179 | 1.2566 | 0.8887 | 2.4342 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Random | 30.0% | 31.1% | -7.50 | 3.8023 | 1.5185 | 0.8622 | 2.4621 |
| Unconditional (training) predictor | - | 10% Burst | 10.1% | 10.1% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 10% Burst | 10.1% | 10.1% | -2.49 | **2.1033** | 1.1844 | 0.8946 | 2.3748 |
| Gaussian Naive Bayes | Mean imputation | 10% Burst | 10.1% | 10.1% | -52.20 | 3.2553 | 1.4453 | 0.8713 | 2.5220 |
| Standard GRU | Mean imputation | 10% Burst | 10.1% | 10.1% | N/A | 3.4686 | 1.1962 | 0.8935 | **2.3303** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Burst | 10.1% | 10.1% | -8.63 | 3.8127 | 1.5241 | 0.8616 | 2.4437 |
| Gaussian Naive Bayes | Forward-fill | 10% Burst | 10.1% | 10.1% | -53.80 | 3.3447 | 1.4947 | 0.8667 | 2.5564 |
| Standard GRU | Forward-fill | 10% Burst | 10.1% | 10.1% | N/A | 3.4773 | 1.2064 | 0.8927 | 2.3425 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Burst | 10.1% | 10.1% | -4.27 | 3.7938 | 1.5058 | 0.8632 | 2.4327 |
| Unconditional (training) predictor | - | 20% Burst | 20.1% | 20.2% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 20% Burst | 20.1% | 20.2% | -3.67 | **2.1056** | 1.1828 | 0.8947 | 2.3766 |
| Gaussian Naive Bayes | Mean imputation | 20% Burst | 20.1% | 20.2% | -50.74 | 3.1656 | 1.4119 | 0.8744 | 2.5135 |
| Standard GRU | Mean imputation | 20% Burst | 20.1% | 20.2% | N/A | 3.4750 | 1.2044 | 0.8929 | **2.3562** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Burst | 20.1% | 20.2% | -13.64 | 3.8487 | 1.5695 | 0.8576 | 2.5033 |
| Gaussian Naive Bayes | Forward-fill | 20% Burst | 20.1% | 20.2% | -54.03 | 3.3475 | 1.5125 | 0.8652 | 2.5865 |
| Standard GRU | Forward-fill | 20% Burst | 20.1% | 20.2% | N/A | 3.4910 | 1.2234 | 0.8914 | 2.3827 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Burst | 20.1% | 20.2% | -5.81 | 3.8161 | 1.5453 | 0.8597 | 2.4881 |
| Unconditional (training) predictor | - | 30% Burst | 29.9% | 30.0% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 30% Burst | 29.9% | 30.0% | -4.77 | **2.1101** | 1.1808 | 0.8949 | **2.3794** |
| Gaussian Naive Bayes | Mean imputation | 30% Burst | 29.9% | 30.0% | -49.33 | 3.0800 | 1.3871 | 0.8768 | 2.5192 |
| Standard GRU | Mean imputation | 30% Burst | 29.9% | 30.0% | N/A | 3.4785 | 1.2090 | 0.8926 | 2.3807 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Burst | 29.9% | 30.0% | -18.16 | 3.8731 | 1.5997 | 0.8549 | 2.5418 |
| Gaussian Naive Bayes | Forward-fill | 30% Burst | 29.9% | 30.0% | -54.45 | 3.3537 | 1.5477 | 0.8620 | 2.6426 |
| Standard GRU | Forward-fill | 30% Burst | 29.9% | 30.0% | N/A | 3.5021 | 1.2368 | 0.8903 | 2.4173 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Burst | 29.9% | 30.0% | -7.32 | 3.8316 | 1.5788 | 0.8568 | 2.5362 |

Masks are drawn over the 40 raw book entries and applied before the features are
derived. A missing best price leaves the mid unknown: the remaining prices are then
measured from the last known mid, and the mid return is unknown. "Inputs unknown"
is the resulting share of the 41 model inputs that are missing.

Bold marks the best value of each metric within a masking regime. MAE and MREC score
each model's point forecast (the predictive median unless configured otherwise);
RMSE scores the expected prediction E[y | evidence]. Target NLL is -log P(|Y - y| <= 0.1 bp)
per horizon under each model's predictive distribution (empirical training
distribution for the unconditional predictor).

## MAE per horizon (x 10^-4)

| Model | Strategy | Masking | k=1 | k=2 | k=3 | k=5 | k=10 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Unconditional (training) predictor | - | 0% (Clean) | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 0% (Clean) | 0.6658 | 0.8663 | 1.0407 | 1.3536 | 2.0078 |
| Gaussian Naive Bayes | Mean imputation | 0% (Clean) | 0.8648 | 1.0233 | 1.2726 | 1.6491 | 2.5307 |
| Standard GRU | Mean imputation | 0% (Clean) | 0.6629 | 0.8601 | 1.0501 | 1.3542 | 2.0045 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 0% (Clean) | 0.9861 | 1.1538 | 1.3187 | 1.6064 | 2.2051 |
| Gaussian Naive Bayes | Forward-fill | 0% (Clean) | 0.8648 | 1.0233 | 1.2726 | 1.6491 | 2.5307 |
| Standard GRU | Forward-fill | 0% (Clean) | 0.6629 | 0.8601 | 1.0501 | 1.3542 | 2.0045 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 0% (Clean) | 0.9861 | 1.1538 | 1.3187 | 1.6064 | 2.2051 |
| Unconditional (training) predictor | - | 10% Random | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 10% Random | 0.6652 | 0.8651 | 1.0394 | 1.3515 | 2.0047 |
| Gaussian Naive Bayes | Mean imputation | 10% Random | 0.8312 | 0.9881 | 1.2487 | 1.6179 | 2.4967 |
| Standard GRU | Mean imputation | 10% Random | 0.6629 | 0.8601 | 1.0603 | 1.3840 | 2.0780 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Random | 1.0196 | 1.2038 | 1.3664 | 1.6641 | 2.3000 |
| Gaussian Naive Bayes | Forward-fill | 10% Random | 0.8715 | 1.0337 | 1.2837 | 1.6656 | 2.5503 |
| Standard GRU | Forward-fill | 10% Random | 0.6629 | 0.8603 | 1.0659 | 1.3893 | 2.0705 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Random | 0.9930 | 1.1707 | 1.3379 | 1.6298 | 2.2511 |
| Unconditional (training) predictor | - | 20% Random | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 20% Random | 0.6649 | 0.8640 | 1.0380 | 1.3489 | 2.0015 |
| Gaussian Naive Bayes | Mean imputation | 20% Random | 0.8033 | 0.9601 | 1.2230 | 1.5799 | 2.4530 |
| Standard GRU | Mean imputation | 20% Random | 0.6629 | 0.8602 | 1.0705 | 1.4086 | 2.1345 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Random | 1.0469 | 1.2433 | 1.4042 | 1.7039 | 2.3592 |
| Gaussian Naive Bayes | Forward-fill | 20% Random | 0.8789 | 1.0450 | 1.2961 | 1.6789 | 2.5648 |
| Standard GRU | Forward-fill | 20% Random | 0.6629 | 0.8605 | 1.0804 | 1.4197 | 2.1298 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Random | 1.0011 | 1.1891 | 1.3578 | 1.6473 | 2.2829 |
| Unconditional (training) predictor | - | 30% Random | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 30% Random | 0.6646 | 0.8638 | 1.0375 | 1.3480 | 1.9986 |
| Gaussian Naive Bayes | Mean imputation | 30% Random | 0.7733 | 0.9361 | 1.1905 | 1.5419 | 2.4018 |
| Standard GRU | Mean imputation | 30% Random | 0.6629 | 0.8602 | 1.0770 | 1.4290 | 2.1806 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Random | 1.0688 | 1.2813 | 1.4384 | 1.7439 | 2.4172 |
| Gaussian Naive Bayes | Forward-fill | 30% Random | 0.8874 | 1.0547 | 1.3075 | 1.6961 | 2.5818 |
| Standard GRU | Forward-fill | 30% Random | 0.6629 | 0.8608 | 1.0985 | 1.4625 | 2.1984 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Random | 1.0094 | 1.2117 | 1.3756 | 1.6741 | 2.3218 |
| Unconditional (training) predictor | - | 10% Burst | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 10% Burst | 0.6654 | 0.8655 | 1.0393 | 1.3497 | 2.0022 |
| Gaussian Naive Bayes | Mean imputation | 10% Burst | 0.8414 | 0.9992 | 1.2596 | 1.6246 | 2.5018 |
| Standard GRU | Mean imputation | 10% Burst | 0.6629 | 0.8602 | 1.0557 | 1.3678 | 2.0343 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Burst | 1.0251 | 1.2035 | 1.3762 | 1.6968 | 2.3191 |
| Gaussian Naive Bayes | Forward-fill | 10% Burst | 0.8820 | 1.0451 | 1.2980 | 1.6819 | 2.5664 |
| Standard GRU | Forward-fill | 10% Burst | 0.6629 | 0.8603 | 1.0652 | 1.3854 | 2.0582 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Burst | 1.0148 | 1.1923 | 1.3643 | 1.6667 | 2.2912 |
| Unconditional (training) predictor | - | 20% Burst | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 20% Burst | 0.6654 | 0.8648 | 1.0383 | 1.3484 | 1.9973 |
| Gaussian Naive Bayes | Mean imputation | 20% Burst | 0.8135 | 0.9772 | 1.2327 | 1.5856 | 2.4503 |
| Standard GRU | Mean imputation | 20% Burst | 0.6629 | 0.8602 | 1.0589 | 1.3787 | 2.0614 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Burst | 1.0547 | 1.2388 | 1.4152 | 1.7506 | 2.3881 |
| Gaussian Naive Bayes | Forward-fill | 20% Burst | 0.8931 | 1.0604 | 1.3144 | 1.7039 | 2.5905 |
| Standard GRU | Forward-fill | 20% Burst | 0.6629 | 0.8605 | 1.0768 | 1.4103 | 2.1064 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Burst | 1.0372 | 1.2242 | 1.3974 | 1.7143 | 2.3536 |
| Unconditional (training) predictor | - | 30% Burst | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 30% Burst | 0.6651 | 0.8642 | 1.0380 | 1.3460 | 1.9906 |
| Gaussian Naive Bayes | Mean imputation | 30% Burst | 0.7912 | 0.9585 | 1.2103 | 1.5591 | 2.4163 |
| Standard GRU | Mean imputation | 30% Burst | 0.6629 | 0.8602 | 1.0599 | 1.3845 | 2.0775 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Burst | 1.0715 | 1.2584 | 1.4379 | 1.7907 | 2.4398 |
| Gaussian Naive Bayes | Forward-fill | 30% Burst | 0.9139 | 1.0884 | 1.3455 | 1.7490 | 2.6417 |
| Standard GRU | Forward-fill | 30% Burst | 0.6629 | 0.8606 | 1.0873 | 1.4307 | 2.1425 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Burst | 1.0543 | 1.2481 | 1.4261 | 1.7569 | 2.4084 |
