## Mean ± standard deviation over 3 runs

Each run uses a different seed for model initialisation, the structure-learning
sample and the test masks.

### Project-plan layout

| Model Architecture | Missing Data Strategy | Masking Level | Exact Marginal Log-Likelihood log P(X_O) | MAE (x 10^-4) | MREC AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Static PC | Exact marginalisation (missing leaves = 1) | 0% (Clean) | -1.17 ± 0.38 (exact) | 1.1876 ± 0.0028 | 0.8943 ± 0.0002 |
| Static PC | Exact marginalisation (missing leaves = 1) | 10% Random | -1.84 ± 0.37 (exact) | 1.1860 ± 0.0018 | 0.8944 ± 0.0001 |
| Static PC | Exact marginalisation (missing leaves = 1) | 30% Random | -3.02 ± 0.32 (exact) | 1.1820 ± 0.0010 | 0.8948 ± 0.0001 |
| Static PC | Exact marginalisation (missing leaves = 1) | 30% Burst | -2.90 ± 0.36 (exact) | 1.1819 ± 0.0013 | 0.8948 ± 0.0001 |
| GRU-GBN | Mean imputation (history) | 30% Random | -28.07 ± 0.39 (imputed history) | 1.5560 ± 0.0070 | 0.8585 ± 0.0007 |
| GRU-GBN | Forward-fill (history) | 30% Random | -3.90 ± 0.18 (imputed history) | 1.4702 ± 0.0086 | 0.8665 ± 0.0009 |
| Gaussian Naive Bayes | Mean imputation | 30% Random | -48.77 ± 0.00 (imputed input) | 1.3523 ± 0.0007 | 0.8799 ± 0.0001 |
| Standard GRU | Forward-fill | 30% Burst | N/A (discriminative) | 1.2109 ± 0.0025 | 0.8924 ± 0.0002 |
| Unconditional (training) predictor | None needed (uses no features) | Any (identical in every regime) | N/A | 1.1681 ± 0.0000 | 0.8960 ± 0.0000 |

### All rows

| Model | Missing-data strategy | Masking | Missing rate | log P(X_O) (nats/sample) | Target NLL, 0.1 bp bins (nats/horizon) | MAE (x 10^-4) | MREC AUC | RMSE of E[y] (x 10^-4) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Unconditional (training) predictor | - | 0% (Clean) | 0.0% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 0% (Clean) | 0.0% | -1.17 ± 0.38 | **2.1061 ± 0.0136** | 1.1876 ± 0.0028 | 0.8943 ± 0.0002 | 2.3718 ± 0.0084 |
| Gaussian Naive Bayes | Mean imputation | 0% (Clean) | 0.0% | -53.52 ± 0.00 | 3.3428 ± 0.0000 | 1.4681 ± 0.0000 | 0.8691 ± 0.0000 | 2.5107 ± 0.0000 |
| Standard GRU | Mean imputation | 0% (Clean) | 0.0% | N/A | 3.4570 ± 0.0036 | 1.1824 ± 0.0037 | 0.8946 ± 0.0003 | **2.2955 ± 0.0036** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 0% (Clean) | 0.0% | -2.08 ± 0.35 | 3.7491 ± 0.0189 | 1.4548 ± 0.0107 | 0.8676 ± 0.0010 | 2.3513 ± 0.0068 |
| Gaussian Naive Bayes | Forward-fill | 0% (Clean) | 0.0% | -53.52 ± 0.00 | 3.3428 ± 0.0000 | 1.4681 ± 0.0000 | 0.8691 ± 0.0000 | 2.5107 ± 0.0000 |
| Standard GRU | Forward-fill | 0% (Clean) | 0.0% | N/A | 3.4570 ± 0.0036 | 1.1824 ± 0.0037 | 0.8946 ± 0.0003 | **2.2955 ± 0.0036** |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 0% (Clean) | 0.0% | -2.08 ± 0.35 | 3.7491 ± 0.0189 | 1.4548 ± 0.0107 | 0.8676 ± 0.0010 | 2.3513 ± 0.0068 |
| Unconditional (training) predictor | - | 10% Random | 10.0% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 10% Random | 10.0% | -1.84 ± 0.37 | **2.1077 ± 0.0124** | 1.1860 ± 0.0018 | 0.8944 ± 0.0001 | 2.3746 ± 0.0072 |
| Gaussian Naive Bayes | Mean imputation | 10% Random | 10.0% | -51.95 ± 0.00 | 3.2569 ± 0.0003 | 1.4306 ± 0.0003 | 0.8726 ± 0.0000 | 2.4941 ± 0.0003 |
| Standard GRU | Mean imputation | 10% Random | 10.0% | N/A | 3.4709 ± 0.0035 | 1.2013 ± 0.0031 | 0.8932 ± 0.0003 | 2.3345 ± 0.0044 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Random | 10.0% | -13.20 ± 0.17 | 3.7838 ± 0.0131 | 1.4955 ± 0.0108 | 0.8639 ± 0.0010 | 2.3820 ± 0.0078 |
| Gaussian Naive Bayes | Forward-fill | 10% Random | 10.0% | -53.52 ± 0.00 | 3.3439 ± 0.0004 | 1.4697 ± 0.0002 | 0.8689 ± 0.0000 | 2.5142 ± 0.0005 |
| Standard GRU | Forward-fill | 10% Random | 10.0% | N/A | 3.4626 ± 0.0035 | 1.1896 ± 0.0035 | 0.8941 ± 0.0003 | **2.3112 ± 0.0041** |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Random | 10.0% | -2.67 ± 0.30 | 3.7544 ± 0.0187 | 1.4597 ± 0.0100 | 0.8672 ± 0.0010 | 2.3636 ± 0.0059 |
| Unconditional (training) predictor | - | 20% Random | 20.0% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 20% Random | 20.0% | -2.46 ± 0.34 | **2.1093 ± 0.0111** | 1.1839 ± 0.0015 | 0.8946 ± 0.0001 | 2.3750 ± 0.0054 |
| Gaussian Naive Bayes | Mean imputation | 20% Random | 20.0% | -50.38 ± 0.00 | 3.1684 ± 0.0003 | 1.3913 ± 0.0012 | 0.8763 ± 0.0001 | 2.4784 ± 0.0011 |
| Standard GRU | Mean imputation | 20% Random | 20.0% | N/A | 3.4829 ± 0.0043 | 1.2172 ± 0.0037 | 0.8919 ± 0.0003 | 2.3681 ± 0.0100 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Random | 20.0% | -21.71 ± 0.29 | 3.8177 ± 0.0106 | 1.5287 ± 0.0096 | 0.8609 ± 0.0009 | 2.4125 ± 0.0091 |
| Gaussian Naive Bayes | Forward-fill | 20% Random | 20.0% | -53.53 ± 0.01 | 3.3446 ± 0.0001 | 1.4718 ± 0.0006 | 0.8688 ± 0.0001 | 2.5189 ± 0.0015 |
| Standard GRU | Forward-fill | 20% Random | 20.0% | N/A | 3.4684 ± 0.0034 | 1.1970 ± 0.0031 | 0.8935 ± 0.0003 | **2.3275 ± 0.0052** |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Random | 20.0% | -3.27 ± 0.25 | 3.7596 ± 0.0185 | 1.4645 ± 0.0088 | 0.8669 ± 0.0009 | 2.3773 ± 0.0052 |
| Unconditional (training) predictor | - | 30% Random | 30.0% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 30% Random | 30.0% | -3.02 ± 0.32 | **2.1112 ± 0.0099** | 1.1820 ± 0.0010 | 0.8948 ± 0.0001 | 2.3782 ± 0.0038 |
| Gaussian Naive Bayes | Mean imputation | 30% Random | 30.0% | -48.77 ± 0.00 | 3.0784 ± 0.0008 | 1.3523 ± 0.0007 | 0.8799 ± 0.0001 | 2.4629 ± 0.0022 |
| Standard GRU | Mean imputation | 30% Random | 30.0% | N/A | 3.4932 ± 0.0036 | 1.2309 ± 0.0024 | 0.8909 ± 0.0002 | 2.3996 ± 0.0097 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Random | 30.0% | -28.07 ± 0.39 | 3.8488 ± 0.0097 | 1.5560 ± 0.0070 | 0.8585 ± 0.0007 | 2.4399 ± 0.0077 |
| Gaussian Naive Bayes | Forward-fill | 30% Random | 30.0% | -53.53 ± 0.00 | 3.3461 ± 0.0005 | 1.4740 ± 0.0010 | 0.8686 ± 0.0001 | 2.5234 ± 0.0003 |
| Standard GRU | Forward-fill | 30% Random | 30.0% | N/A | 3.4756 ± 0.0032 | 1.2063 ± 0.0028 | 0.8928 ± 0.0002 | **2.3457 ± 0.0023** |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Random | 30.0% | -3.90 ± 0.18 | 3.7663 ± 0.0177 | 1.4702 ± 0.0086 | 0.8665 ± 0.0009 | 2.3903 ± 0.0053 |
| Unconditional (training) predictor | - | 10% Burst | 10.1% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 10% Burst | 10.1% | -1.78 ± 0.37 | **2.1079 ± 0.0123** | 1.1853 ± 0.0024 | 0.8945 ± 0.0002 | 2.3735 ± 0.0077 |
| Gaussian Naive Bayes | Mean imputation | 10% Burst | 10.1% | -51.93 ± 0.01 | 3.2541 ± 0.0011 | 1.4234 ± 0.0013 | 0.8732 ± 0.0001 | 2.4868 ± 0.0021 |
| Standard GRU | Mean imputation | 10% Burst | 10.1% | N/A | 3.4606 ± 0.0029 | 1.1874 ± 0.0026 | 0.8943 ± 0.0002 | **2.3138 ± 0.0005** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Burst | 10.1% | -7.14 ± 0.32 | 3.7830 ± 0.0154 | 1.4851 ± 0.0092 | 0.8649 ± 0.0010 | 2.3848 ± 0.0054 |
| Gaussian Naive Bayes | Forward-fill | 10% Burst | 10.1% | -53.53 ± 0.02 | 3.3427 ± 0.0003 | 1.4703 ± 0.0012 | 0.8689 ± 0.0001 | 2.5166 ± 0.0017 |
| Standard GRU | Forward-fill | 10% Burst | 10.1% | N/A | 3.4650 ± 0.0031 | 1.1926 ± 0.0029 | 0.8938 ± 0.0002 | 2.3208 ± 0.0049 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Burst | 10.1% | -2.86 ± 0.28 | 3.7617 ± 0.0176 | 1.4648 ± 0.0105 | 0.8668 ± 0.0010 | 2.3728 ± 0.0060 |
| Unconditional (training) predictor | - | 20% Burst | 20.0% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 20% Burst | 20.0% | -2.34 ± 0.35 | **2.1094 ± 0.0119** | 1.1835 ± 0.0010 | 0.8947 ± 0.0001 | 2.3749 ± 0.0065 |
| Gaussian Naive Bayes | Mean imputation | 20% Burst | 20.0% | -50.34 ± 0.01 | 3.1644 ± 0.0004 | 1.3791 ± 0.0014 | 0.8774 ± 0.0001 | 2.4636 ± 0.0016 |
| Standard GRU | Mean imputation | 20% Burst | 20.0% | N/A | 3.4637 ± 0.0034 | 1.1917 ± 0.0032 | 0.8940 ± 0.0003 | **2.3290 ± 0.0037** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Burst | 20.0% | -11.63 ± 0.11 | 3.8100 ± 0.0117 | 1.5068 ± 0.0062 | 0.8631 ± 0.0007 | 2.4122 ± 0.0017 |
| Gaussian Naive Bayes | Forward-fill | 20% Burst | 20.0% | -53.55 ± 0.02 | 3.3428 ± 0.0012 | 1.4739 ± 0.0009 | 0.8687 ± 0.0001 | 2.5253 ± 0.0014 |
| Standard GRU | Forward-fill | 20% Burst | 20.0% | N/A | 3.4742 ± 0.0038 | 1.2045 ± 0.0037 | 0.8929 ± 0.0003 | 2.3467 ± 0.0108 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Burst | 20.0% | -3.53 ± 0.18 | 3.7746 ± 0.0132 | 1.4735 ± 0.0074 | 0.8661 ± 0.0008 | 2.3910 ± 0.0010 |
| Unconditional (training) predictor | - | 30% Burst | 30.1% | N/A | 2.2744 ± 0.0000 | **1.1681 ± 0.0000** | **0.8960 ± 0.0000** | 2.4011 ± 0.0000 |
| Static PC | Exact marginalisation | 30% Burst | 30.1% | -2.90 ± 0.36 | **2.1119 ± 0.0107** | 1.1819 ± 0.0013 | 0.8948 ± 0.0001 | 2.3775 ± 0.0062 |
| Gaussian Naive Bayes | Mean imputation | 30% Burst | 30.1% | -48.74 ± 0.01 | 3.0798 ± 0.0011 | 1.3401 ± 0.0017 | 0.8810 ± 0.0001 | 2.4474 ± 0.0022 |
| Standard GRU | Mean imputation | 30% Burst | 30.1% | N/A | 3.4670 ± 0.0018 | 1.1962 ± 0.0016 | 0.8936 ± 0.0001 | **2.3494 ± 0.0032** |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Burst | 30.1% | -15.57 ± 0.50 | 3.8364 ± 0.0040 | 1.5211 ± 0.0076 | 0.8619 ± 0.0008 | 2.4326 ± 0.0069 |
| Gaussian Naive Bayes | Forward-fill | 30% Burst | 30.1% | -53.58 ± 0.04 | 3.3474 ± 0.0003 | 1.4778 ± 0.0007 | 0.8683 ± 0.0001 | 2.5309 ± 0.0030 |
| Standard GRU | Forward-fill | 30% Burst | 30.1% | N/A | 3.4792 ± 0.0031 | 1.2109 ± 0.0025 | 0.8924 ± 0.0002 | 2.3654 ± 0.0090 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Burst | 30.1% | -4.16 ± 0.16 | 3.7844 ± 0.0116 | 1.4807 ± 0.0100 | 0.8656 ± 0.0010 | 2.4052 ± 0.0060 |
