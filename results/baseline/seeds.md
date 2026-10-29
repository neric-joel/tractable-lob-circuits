## Mean ± standard deviation over 3 runs

Each run uses a different seed for model initialisation, the structure-learning
sample and the test masks.

### Project-plan layout

| Model Architecture | Missing Data Strategy | Masking Level | Exact Marginal Log-Likelihood log P(X_O) | MAE (x 10^-4) | MREC AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Static PC | Exact marginalisation (missing leaves = 1) | 0% (Clean) | -1.17 ± 0.38 (exact) | 1.1876 ± 0.0028 | 0.8943 ± 0.0002 |
| Static PC | Exact marginalisation (missing leaves = 1) | 10% Random | -2.63 ± 0.34 (exact) | 1.1862 ± 0.0021 | 0.8944 ± 0.0002 |
| Static PC | Exact marginalisation (missing leaves = 1) | 30% Random | -5.20 ± 0.27 (exact) | 1.1835 ± 0.0013 | 0.8947 ± 0.0001 |
| Static PC | Exact marginalisation (missing leaves = 1) | 30% Burst | -4.94 ± 0.32 (exact) | 1.1837 ± 0.0027 | 0.8947 ± 0.0002 |
| GRU-GBN | Mean imputation (history) | 30% Random | -30.28 ± 0.50 (imputed history) | 1.5973 ± 0.0099 | 0.8549 ± 0.0009 |
| GRU-GBN | Forward-fill (history) | 30% Random | -7.48 ± 0.19 (imputed history) | 1.5339 ± 0.0134 | 0.8609 ± 0.0012 |
| Gaussian Naive Bayes | Mean imputation | 30% Random | -48.93 ± 0.00 (imputed input) | 1.3694 ± 0.0014 | 0.8785 ± 0.0001 |
| Standard GRU | Forward-fill | 30% Burst | N/A (discriminative) | 1.2313 ± 0.0052 | 0.8908 ± 0.0005 |
| Unconditional (training) predictor | None needed (uses no features) | Any (identical in every regime) | N/A | 1.1681 ± 0.0000 | 0.8960 ± 0.0000 |

### All rows

| Model | Missing-data strategy | Masking | Book entries missing | Inputs unknown | log P(X_O) (nats/sample) | Target NLL, 0.1 bp bins (nats/horizon) | MAE (x 10^-4) | MREC AUC | RMSE of E[y] (x 10^-4) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Unconditional (training) predictor | - | 0% (Clean) | 0.0% | 0.0% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 0% (Clean) | 0.0% | 0.0% | -1.17 ± 0.38 | **2.1061 ± 0.0136** | 1.1876 ± 0.0028 | 0.8943 ± 0.0002 | 2.3718 ± 0.0084 |
| Gaussian Naive Bayes | Mean imputation | 0% (Clean) | 0.0% | 0.0% | -53.52 ± 0.00 | 3.3428 ± 0.0000 | 1.4681 ± 0.0000 | 0.8691 ± 0.0000 | 2.5107 ± 0.0000 |
| Standard GRU | Mean imputation | 0% (Clean) | 0.0% | 0.0% | N/A | 3.4570 ± 0.0036 | 1.1823 ± 0.0037 | 0.8946 ± 0.0003 | **2.2955 ± 0.0036** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 0% (Clean) | 0.0% | 0.0% | -2.08 ± 0.35 | 3.7491 ± 0.0189 | 1.4548 ± 0.0107 | 0.8676 ± 0.0010 | 2.3513 ± 0.0068 |
| Gaussian Naive Bayes | Forward-fill | 0% (Clean) | 0.0% | 0.0% | -53.52 ± 0.00 | 3.3428 ± 0.0000 | 1.4681 ± 0.0000 | 0.8691 ± 0.0000 | 2.5107 ± 0.0000 |
| Standard GRU | Forward-fill | 0% (Clean) | 0.0% | 0.0% | N/A | 3.4570 ± 0.0036 | 1.1823 ± 0.0037 | 0.8946 ± 0.0003 | **2.2955 ± 0.0036** |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 0% (Clean) | 0.0% | 0.0% | -2.08 ± 0.35 | 3.7491 ± 0.0189 | 1.4548 ± 0.0107 | 0.8676 ± 0.0010 | 2.3513 ± 0.0068 |
| Unconditional (training) predictor | - | 10% Random | 10.0% | 10.6% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 10% Random | 10.0% | 10.6% | -2.63 ± 0.34 | **2.1126 ± 0.0097** | 1.1862 ± 0.0021 | 0.8944 ± 0.0002 | 2.3756 ± 0.0062 |
| Gaussian Naive Bayes | Mean imputation | 10% Random | 10.0% | 10.6% | -51.97 ± 0.00 | 3.2611 ± 0.0002 | 1.4361 ± 0.0014 | 0.8722 ± 0.0001 | 2.5099 ± 0.0036 |
| Standard GRU | Mean imputation | 10% Random | 10.0% | 10.6% | N/A | 3.4755 ± 0.0038 | 1.2070 ± 0.0035 | 0.8927 ± 0.0003 | 2.3501 ± 0.0067 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Random | 10.0% | 10.6% | -14.24 ± 0.15 | 3.7908 ± 0.0136 | 1.5111 ± 0.0094 | 0.8626 ± 0.0009 | 2.4080 ± 0.0051 |
| Gaussian Naive Bayes | Forward-fill | 10% Random | 10.0% | 10.6% | -53.62 ± 0.00 | 3.3449 ± 0.0003 | 1.4799 ± 0.0010 | 0.8680 ± 0.0001 | 2.5345 ± 0.0015 |
| Standard GRU | Forward-fill | 10% Random | 10.0% | 10.6% | N/A | 3.4792 ± 0.0026 | 1.2104 ± 0.0023 | 0.8924 ± 0.0002 | **2.3474 ± 0.0101** |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Random | 10.0% | 10.6% | -3.96 ± 0.26 | 3.7652 ± 0.0149 | 1.4821 ± 0.0083 | 0.8653 ± 0.0008 | 2.3947 ± 0.0041 |
| Unconditional (training) predictor | - | 20% Random | 20.0% | 21.0% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 20% Random | 20.0% | 21.0% | -3.96 ± 0.29 | **2.1179 ± 0.0070** | 1.1850 ± 0.0019 | 0.8946 ± 0.0002 | **2.3800 ± 0.0052** |
| Gaussian Naive Bayes | Mean imputation | 20% Random | 20.0% | 21.0% | -50.44 ± 0.01 | 3.1747 ± 0.0001 | 1.4027 ± 0.0011 | 0.8754 ± 0.0001 | 2.5076 ± 0.0005 |
| Standard GRU | Mean imputation | 20% Random | 20.0% | 21.0% | N/A | 3.4893 ± 0.0040 | 1.2252 ± 0.0031 | 0.8913 ± 0.0003 | 2.3947 ± 0.0096 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Random | 20.0% | 21.0% | -23.45 ± 0.37 | 3.8287 ± 0.0107 | 1.5564 ± 0.0114 | 0.8585 ± 0.0011 | 2.4562 ± 0.0073 |
| Gaussian Naive Bayes | Forward-fill | 20% Random | 20.0% | 21.0% | -53.75 ± 0.00 | 3.3455 ± 0.0008 | 1.4915 ± 0.0013 | 0.8671 ± 0.0001 | 2.5581 ± 0.0009 |
| Standard GRU | Forward-fill | 20% Random | 20.0% | 21.0% | N/A | 3.4949 ± 0.0017 | 1.2303 ± 0.0005 | 0.8908 ± 0.0001 | 2.3904 ± 0.0065 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Random | 20.0% | 21.0% | -5.73 ± 0.19 | 3.7787 ± 0.0127 | 1.5052 ± 0.0109 | 0.8633 ± 0.0010 | 2.4332 ± 0.0082 |
| Unconditional (training) predictor | - | 30% Random | 30.0% | 31.1% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 30% Random | 30.0% | 31.1% | -5.20 ± 0.27 | **2.1230 ± 0.0052** | 1.1835 ± 0.0013 | 0.8947 ± 0.0001 | **2.3834 ± 0.0038** |
| Gaussian Naive Bayes | Mean imputation | 30% Random | 30.0% | 31.1% | -48.93 ± 0.00 | 3.0856 ± 0.0005 | 1.3694 ± 0.0014 | 0.8785 ± 0.0001 | 2.5027 ± 0.0018 |
| Standard GRU | Mean imputation | 30% Random | 30.0% | 31.1% | N/A | 3.5003 ± 0.0052 | 1.2397 ± 0.0043 | 0.8902 ± 0.0004 | 2.4324 ± 0.0123 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Random | 30.0% | 31.1% | -30.28 ± 0.50 | 3.8665 ± 0.0093 | 1.5973 ± 0.0099 | 0.8549 ± 0.0009 | 2.5052 ± 0.0073 |
| Gaussian Naive Bayes | Forward-fill | 30% Random | 30.0% | 31.1% | -53.95 ± 0.01 | 3.3475 ± 0.0023 | 1.5081 ± 0.0025 | 0.8656 ± 0.0002 | 2.5850 ± 0.0043 |
| Standard GRU | Forward-fill | 30% Random | 30.0% | 31.1% | N/A | 3.5169 ± 0.0049 | 1.2578 ± 0.0042 | 0.8887 ± 0.0004 | 2.4401 ± 0.0190 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Random | 30.0% | 31.1% | -7.48 ± 0.19 | 3.7978 ± 0.0055 | 1.5339 ± 0.0134 | 0.8609 ± 0.0012 | 2.4798 ± 0.0157 |
| Unconditional (training) predictor | - | 10% Burst | 10.1% | 10.1% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 10% Burst | 10.1% | 10.1% | -2.67 ± 0.42 | **2.1099 ± 0.0125** | 1.1860 ± 0.0026 | 0.8944 ± 0.0002 | 2.3747 ± 0.0079 |
| Gaussian Naive Bayes | Mean imputation | 10% Burst | 10.1% | 10.1% | -52.20 ± 0.03 | 3.2558 ± 0.0018 | 1.4460 ± 0.0033 | 0.8712 ± 0.0003 | 2.5218 ± 0.0065 |
| Standard GRU | Mean imputation | 10% Burst | 10.1% | 10.1% | N/A | 3.4649 ± 0.0038 | 1.1928 ± 0.0036 | 0.8938 ± 0.0003 | **2.3321 ± 0.0056** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Burst | 10.1% | 10.1% | -8.32 ± 0.32 | 3.8033 ± 0.0113 | 1.5267 ± 0.0040 | 0.8613 ± 0.0006 | 2.4503 ± 0.0161 |
| Gaussian Naive Bayes | Forward-fill | 10% Burst | 10.1% | 10.1% | -53.82 ± 0.03 | 3.3453 ± 0.0015 | 1.4944 ± 0.0031 | 0.8667 ± 0.0003 | 2.5557 ± 0.0062 |
| Standard GRU | Forward-fill | 10% Burst | 10.1% | 10.1% | N/A | 3.4720 ± 0.0053 | 1.2011 ± 0.0053 | 0.8932 ± 0.0005 | 2.3458 ± 0.0108 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Burst | 10.1% | 10.1% | -3.96 ± 0.28 | 3.7809 ± 0.0135 | 1.5080 ± 0.0039 | 0.8630 ± 0.0005 | 2.4427 ± 0.0177 |
| Unconditional (training) predictor | - | 20% Burst | 20.0% | 20.1% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 20% Burst | 20.0% | 20.1% | -3.85 ± 0.41 | **2.1130 ± 0.0125** | 1.1849 ± 0.0021 | 0.8946 ± 0.0002 | 2.3785 ± 0.0076 |
| Gaussian Naive Bayes | Mean imputation | 20% Burst | 20.0% | 20.1% | -50.77 ± 0.05 | 3.1671 ± 0.0013 | 1.4136 ± 0.0018 | 0.8743 ± 0.0001 | 2.5180 ± 0.0040 |
| Standard GRU | Mean imputation | 20% Burst | 20.0% | 20.1% | N/A | 3.4714 ± 0.0041 | 1.2013 ± 0.0037 | 0.8932 ± 0.0003 | **2.3605 ± 0.0118** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Burst | 20.0% | 20.1% | -13.72 ± 0.11 | 3.8431 ± 0.0055 | 1.5749 ± 0.0047 | 0.8570 ± 0.0005 | 2.5094 ± 0.0143 |
| Gaussian Naive Bayes | Forward-fill | 20% Burst | 20.0% | 20.1% | -54.07 ± 0.06 | 3.3480 ± 0.0017 | 1.5167 ± 0.0040 | 0.8648 ± 0.0003 | 2.5941 ± 0.0070 |
| Standard GRU | Forward-fill | 20% Burst | 20.0% | 20.1% | N/A | 3.4876 ± 0.0055 | 1.2207 ± 0.0052 | 0.8916 ± 0.0004 | 2.3946 ± 0.0259 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Burst | 20.0% | 20.1% | -5.54 ± 0.24 | 3.8087 ± 0.0071 | 1.5486 ± 0.0044 | 0.8595 ± 0.0005 | 2.5000 ± 0.0160 |
| Unconditional (training) predictor | - | 30% Burst | 30.1% | 30.1% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 30% Burst | 30.1% | 30.1% | -4.94 ± 0.32 | **2.1183 ± 0.0113** | 1.1837 ± 0.0027 | 0.8947 ± 0.0002 | **2.3826 ± 0.0079** |
| Gaussian Naive Bayes | Mean imputation | 30% Burst | 30.1% | 30.1% | -49.32 ± 0.06 | 3.0814 ± 0.0020 | 1.3847 ± 0.0074 | 0.8770 ± 0.0006 | 2.5165 ± 0.0125 |
| Standard GRU | Mean imputation | 30% Burst | 30.1% | 30.1% | N/A | 3.4758 ± 0.0032 | 1.2075 ± 0.0024 | 0.8927 ± 0.0002 | 2.3854 ± 0.0089 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Burst | 30.1% | 30.1% | -18.79 ± 0.55 | 3.8749 ± 0.0022 | 1.6061 ± 0.0063 | 0.8542 ± 0.0007 | 2.5483 ± 0.0056 |
| Gaussian Naive Bayes | Forward-fill | 30% Burst | 30.1% | 30.1% | -54.40 ± 0.09 | 3.3542 ± 0.0017 | 1.5439 ± 0.0074 | 0.8623 ± 0.0007 | 2.6358 ± 0.0144 |
| Standard GRU | Forward-fill | 30% Burst | 30.1% | 30.1% | N/A | 3.4960 ± 0.0059 | 1.2313 ± 0.0052 | 0.8908 ± 0.0005 | 2.4228 ± 0.0206 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Burst | 30.1% | 30.1% | -7.19 ± 0.12 | 3.8295 ± 0.0075 | 1.5823 ± 0.0082 | 0.8565 ± 0.0008 | 2.5488 ± 0.0116 |
