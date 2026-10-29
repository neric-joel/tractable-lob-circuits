## Summary (project-plan layout)

| Model Architecture | Missing Data Strategy | Masking Level | Exact Marginal Log-Likelihood log P(X_O) | MAE (x 10^-4) | MREC AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Static PC | Exact marginalisation (missing leaves = 1) | 0% (Clean) | -0.97 (exact) | 1.1868 | 0.8944 |
| Static PC | Exact marginalisation (missing leaves = 1) | 10% Random | -1.64 (exact) | 1.1853 | 0.8945 |
| Static PC | Exact marginalisation (missing leaves = 1) | 30% Random | -2.85 (exact) | 1.1809 | 0.8949 |
| Static PC | Exact marginalisation (missing leaves = 1) | 30% Burst | -2.71 (exact) | 1.1806 | 0.8949 |
| GRU-GBN | Mean imputation (history) | 30% Random | -27.62 (imputed history) | 1.5537 | 0.8587 |
| GRU-GBN | Forward-fill (history) | 30% Random | -4.04 (imputed history) | 1.4690 | 0.8666 |
| Gaussian Naive Bayes | Mean imputation | 30% Random | -48.77 (imputed input) | 1.3517 | 0.8800 |
| Standard GRU | Forward-fill | 30% Burst | N/A (discriminative) | 1.2136 | 0.8922 |
| Unconditional (training) predictor | None needed (uses no features) | Any (identical in every regime) | N/A | 1.1681 | 0.8960 |

The unconditional reference and every other strategy are in the full table below.

## Baseline comparison

| Model | Missing-data strategy | Masking | Missing rate | log P(X_O) (nats/sample) | Target NLL, 0.1 bp bins (nats/horizon) | MAE (x 10^-4) | MREC AUC | RMSE of E[y] (x 10^-4) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Unconditional (training) predictor | - | 0% (Clean) | 0.0% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 0% (Clean) | 0.0% | -0.97 | **2.0995** | 1.1868 | 0.8944 | 2.3735 |
| Gaussian Naive Bayes | Mean imputation | 0% (Clean) | 0.0% | -53.52 | 3.3428 | 1.4681 | 0.8691 | 2.5107 |
| Standard GRU | Mean imputation | 0% (Clean) | 0.0% | N/A | 3.4608 | 1.1864 | 0.8943 | **2.2977** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 0% (Clean) | 0.0% | -2.43 | 3.7647 | 1.4540 | 0.8678 | 2.3544 |
| Gaussian Naive Bayes | Forward-fill | 0% (Clean) | 0.0% | -53.52 | 3.3428 | 1.4681 | 0.8691 | 2.5107 |
| Standard GRU | Forward-fill | 0% (Clean) | 0.0% | N/A | 3.4608 | 1.1864 | 0.8943 | **2.2977** |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 0% (Clean) | 0.0% | -2.43 | 3.7647 | 1.4540 | 0.8678 | 2.3544 |
| Unconditional (training) predictor | - | 10% Random | 10.0% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 10% Random | 10.0% | -1.64 | **2.1018** | 1.1853 | 0.8945 | 2.3763 |
| Gaussian Naive Bayes | Mean imputation | 10% Random | 10.0% | -51.95 | 3.2570 | 1.4308 | 0.8726 | 2.4939 |
| Standard GRU | Mean imputation | 10% Random | 10.0% | N/A | 3.4742 | 1.2041 | 0.8929 | 2.3299 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Random | 10.0% | -13.00 | 3.7917 | 1.4935 | 0.8641 | 2.3845 |
| Gaussian Naive Bayes | Forward-fill | 10% Random | 10.0% | -53.52 | 3.3438 | 1.4698 | 0.8689 | 2.5138 |
| Standard GRU | Forward-fill | 10% Random | 10.0% | N/A | 3.4663 | 1.1932 | 0.8938 | **2.3118** |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Random | 10.0% | -2.96 | 3.7699 | 1.4591 | 0.8674 | 2.3666 |
| Unconditional (training) predictor | - | 20% Random | 20.0% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 20% Random | 20.0% | -2.28 | **2.1032** | 1.1827 | 0.8947 | 2.3762 |
| Gaussian Naive Bayes | Mean imputation | 20% Random | 20.0% | -50.38 | 3.1681 | 1.3919 | 0.8762 | 2.4793 |
| Standard GRU | Mean imputation | 20% Random | 20.0% | N/A | 3.4864 | 1.2199 | 0.8917 | 2.3574 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Random | 20.0% | -21.38 | 3.8178 | 1.5255 | 0.8612 | 2.4144 |
| Gaussian Naive Bayes | Forward-fill | 20% Random | 20.0% | -53.54 | 3.3446 | 1.4723 | 0.8687 | 2.5206 |
| Standard GRU | Forward-fill | 20% Random | 20.0% | N/A | 3.4720 | 1.2004 | 0.8932 | **2.3262** |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Random | 20.0% | -3.51 | 3.7748 | 1.4640 | 0.8670 | 2.3801 |
| Unconditional (training) predictor | - | 30% Random | 30.0% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 30% Random | 30.0% | -2.85 | **2.1056** | 1.1809 | 0.8949 | 2.3788 |
| Gaussian Naive Bayes | Mean imputation | 30% Random | 30.0% | -48.77 | 3.0775 | 1.3517 | 0.8800 | 2.4628 |
| Standard GRU | Mean imputation | 30% Random | 30.0% | N/A | 3.4963 | 1.2329 | 0.8907 | 2.3885 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Random | 30.0% | -27.62 | 3.8431 | 1.5537 | 0.8587 | 2.4446 |
| Gaussian Naive Bayes | Forward-fill | 30% Random | 30.0% | -53.53 | 3.3457 | 1.4737 | 0.8686 | 2.5232 |
| Standard GRU | Forward-fill | 30% Random | 30.0% | N/A | 3.4792 | 1.2095 | 0.8925 | **2.3442** |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Random | 30.0% | -4.04 | 3.7808 | 1.4690 | 0.8666 | 2.3935 |
| Unconditional (training) predictor | - | 10% Burst | 10.1% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 10% Burst | 10.1% | -1.59 | **2.1020** | 1.1843 | 0.8946 | 2.3746 |
| Gaussian Naive Bayes | Mean imputation | 10% Burst | 10.1% | -51.94 | 3.2544 | 1.4224 | 0.8733 | 2.4859 |
| Standard GRU | Mean imputation | 10% Burst | 10.1% | N/A | 3.4636 | 1.1902 | 0.8940 | **2.3138** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Burst | 10.1% | -7.38 | 3.7937 | 1.4832 | 0.8652 | 2.3869 |
| Gaussian Naive Bayes | Forward-fill | 10% Burst | 10.1% | -53.51 | 3.3426 | 1.4689 | 0.8690 | 2.5150 |
| Standard GRU | Forward-fill | 10% Burst | 10.1% | N/A | 3.4678 | 1.1952 | 0.8936 | 2.3195 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Burst | 10.1% | -3.14 | 3.7757 | 1.4634 | 0.8670 | 2.3730 |
| Unconditional (training) predictor | - | 20% Burst | 20.1% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 20% Burst | 20.1% | -2.14 | **2.1032** | 1.1828 | 0.8947 | 2.3764 |
| Gaussian Naive Bayes | Mean imputation | 20% Burst | 20.1% | -50.34 | 3.1641 | 1.3778 | 0.8775 | 2.4622 |
| Standard GRU | Mean imputation | 20% Burst | 20.1% | N/A | 3.4670 | 1.1947 | 0.8937 | **2.3311** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Burst | 20.1% | -11.51 | 3.8196 | 1.5018 | 0.8637 | 2.4137 |
| Gaussian Naive Bayes | Forward-fill | 20% Burst | 20.1% | -53.54 | 3.3441 | 1.4734 | 0.8687 | 2.5238 |
| Standard GRU | Forward-fill | 20% Burst | 20.1% | N/A | 3.4767 | 1.2064 | 0.8928 | 2.3470 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Burst | 20.1% | -3.69 | 3.7859 | 1.4716 | 0.8663 | 2.3902 |
| Unconditional (training) predictor | - | 30% Burst | 29.9% | N/A | 2.2744 | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 30% Burst | 29.9% | -2.71 | **2.1056** | 1.1806 | 0.8949 | 2.3784 |
| Gaussian Naive Bayes | Mean imputation | 30% Burst | 29.9% | -48.74 | 3.0787 | 1.3417 | 0.8808 | 2.4488 |
| Standard GRU | Mean imputation | 30% Burst | 29.9% | N/A | 3.4678 | 1.1959 | 0.8936 | **2.3461** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Burst | 29.9% | -15.00 | 3.8390 | 1.5139 | 0.8626 | 2.4318 |
| Gaussian Naive Bayes | Forward-fill | 30% Burst | 29.9% | -53.62 | 3.3476 | 1.4784 | 0.8683 | 2.5344 |
| Standard GRU | Forward-fill | 30% Burst | 29.9% | N/A | 3.4825 | 1.2136 | 0.8922 | 2.3665 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Burst | 29.9% | -4.28 | 3.7925 | 1.4781 | 0.8658 | 2.4024 |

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
| Static PC | Exact marginalisation | 10% Random | 0.6657 | 0.8658 | 1.0400 | 1.3516 | 2.0034 |
| Gaussian Naive Bayes | Mean imputation | 10% Random | 0.8290 | 0.9838 | 1.2438 | 1.6082 | 2.4892 |
| Standard GRU | Mean imputation | 10% Random | 0.6629 | 0.8601 | 1.0578 | 1.3766 | 2.0632 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Random | 1.0144 | 1.1875 | 1.3511 | 1.6486 | 2.2660 |
| Gaussian Naive Bayes | Forward-fill | 10% Random | 0.8646 | 1.0238 | 1.2734 | 1.6509 | 2.5363 |
| Standard GRU | Forward-fill | 10% Random | 0.6629 | 0.8601 | 1.0543 | 1.3631 | 2.0258 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Random | 0.9862 | 1.1551 | 1.3203 | 1.6158 | 2.2183 |
| Unconditional (training) predictor | - | 20% Random | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 20% Random | 0.6655 | 0.8650 | 1.0387 | 1.3478 | 1.9964 |
| Gaussian Naive Bayes | Mean imputation | 20% Random | 0.7973 | 0.9505 | 1.2115 | 1.5660 | 2.4340 |
| Standard GRU | Mean imputation | 20% Random | 0.6629 | 0.8602 | 1.0653 | 1.3984 | 2.1128 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Random | 1.0362 | 1.2141 | 1.3786 | 1.6836 | 2.3152 |
| Gaussian Naive Bayes | Forward-fill | 20% Random | 0.8648 | 1.0245 | 1.2758 | 1.6562 | 2.5401 |
| Standard GRU | Forward-fill | 20% Random | 0.6629 | 0.8602 | 1.0588 | 1.3733 | 2.0468 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Random | 0.9861 | 1.1568 | 1.3244 | 1.6233 | 2.2295 |
| Unconditional (training) predictor | - | 30% Random | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 30% Random | 0.6651 | 0.8642 | 1.0375 | 1.3460 | 1.9917 |
| Gaussian Naive Bayes | Mean imputation | 30% Random | 0.7627 | 0.9224 | 1.1742 | 1.5185 | 2.3806 |
| Standard GRU | Mean imputation | 30% Random | 0.6629 | 0.8602 | 1.0703 | 1.4142 | 2.1570 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Random | 1.0516 | 1.2370 | 1.4021 | 1.7165 | 2.3612 |
| Gaussian Naive Bayes | Forward-fill | 30% Random | 0.8653 | 1.0248 | 1.2769 | 1.6572 | 2.5444 |
| Standard GRU | Forward-fill | 30% Random | 0.6629 | 0.8602 | 1.0644 | 1.3858 | 2.0741 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Random | 0.9854 | 1.1582 | 1.3266 | 1.6302 | 2.2445 |
| Unconditional (training) predictor | - | 10% Burst | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 10% Burst | 0.6655 | 0.8655 | 1.0392 | 1.3495 | 2.0020 |
| Gaussian Naive Bayes | Mean imputation | 10% Burst | 0.8263 | 0.9811 | 1.2373 | 1.5967 | 2.4703 |
| Standard GRU | Mean imputation | 10% Burst | 0.6629 | 0.8601 | 1.0503 | 1.3583 | 2.0193 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Burst | 0.9993 | 1.1692 | 1.3386 | 1.6503 | 2.2583 |
| Gaussian Naive Bayes | Forward-fill | 10% Burst | 0.8636 | 1.0211 | 1.2735 | 1.6519 | 2.5346 |
| Standard GRU | Forward-fill | 10% Burst | 0.6629 | 0.8601 | 1.0549 | 1.3665 | 2.0317 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Burst | 0.9890 | 1.1574 | 1.3248 | 1.6179 | 2.2280 |
| Unconditional (training) predictor | - | 20% Burst | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 20% Burst | 0.6654 | 0.8648 | 1.0384 | 1.3484 | 1.9972 |
| Gaussian Naive Bayes | Mean imputation | 20% Burst | 0.7903 | 0.9487 | 1.1996 | 1.5423 | 2.4083 |
| Standard GRU | Mean imputation | 20% Burst | 0.6629 | 0.8601 | 1.0505 | 1.3638 | 2.0361 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Burst | 1.0081 | 1.1796 | 1.3537 | 1.6756 | 2.2922 |
| Gaussian Naive Bayes | Forward-fill | 20% Burst | 0.8634 | 1.0192 | 1.2747 | 1.6579 | 2.5520 |
| Standard GRU | Forward-fill | 20% Burst | 0.6629 | 0.8602 | 1.0608 | 1.3822 | 2.0659 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Burst | 0.9894 | 1.1608 | 1.3303 | 1.6296 | 2.2478 |
| Unconditional (training) predictor | - | 30% Burst | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 30% Burst | 0.6652 | 0.8643 | 1.0379 | 1.3457 | 1.9899 |
| Gaussian Naive Bayes | Mean imputation | 30% Burst | 0.7614 | 0.9248 | 1.1671 | 1.5009 | 2.3541 |
| Standard GRU | Mean imputation | 30% Burst | 0.6629 | 0.8601 | 1.0488 | 1.3637 | 2.0441 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Burst | 1.0110 | 1.1863 | 1.3619 | 1.6939 | 2.3163 |
| Gaussian Naive Bayes | Forward-fill | 30% Burst | 0.8652 | 1.0216 | 1.2800 | 1.6656 | 2.5596 |
| Standard GRU | Forward-fill | 30% Burst | 0.6629 | 0.8603 | 1.0654 | 1.3923 | 2.0870 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Burst | 0.9898 | 1.1643 | 1.3372 | 1.6375 | 2.2617 |
