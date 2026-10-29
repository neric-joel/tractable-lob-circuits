## Baseline comparison

| Model | Missing-data strategy | Masking | Missing rate | log P(X_O) (nats/sample) | Target NLL (nats/horizon) | MAE (x 10^-4) | MREC AUC | RMSE of E[y] (x 10^-4) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Unconditional (training) predictor | - | 0% (Clean) | 0.0% | N/A | N/A | **1.1681** | **0.8960** | 2.4011 |
| Static PC | Exact marginalisation | 0% (Clean) | 0.0% | -4.83 | -1.8152 | 1.1845 | 0.8945 | 2.3626 |
| Gaussian Naive Bayes | Mean imputation | 0% (Clean) | 0.0% | -53.52 | 0.1412 | 1.4681 | 0.8691 | 2.5107 |
| Standard GRU | Mean imputation | 0% (Clean) | 0.0% | N/A | 0.6586 | 1.1841 | 0.8945 | 2.3366 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 0% (Clean) | 0.0% | -1.47 | 0.9865 | 1.4888 | 0.8641 | 2.3690 |
| Gaussian Naive Bayes | Forward-fill | 0% (Clean) | 0.0% | -53.52 | 0.1412 | 1.4681 | 0.8691 | 2.5107 |
| Standard GRU | Forward-fill | 0% (Clean) | 0.0% | N/A | 0.6586 | 1.1841 | 0.8945 | 2.3366 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 0% (Clean) | 0.0% | -1.47 | 0.9865 | 1.4888 | 0.8641 | 2.3690 |
| Static PC | Exact marginalisation | 10% Random | 10.0% | -5.07 | -1.8141 | **1.1831** | **0.8946** | 2.3642 |
| Gaussian Naive Bayes | Mean imputation | 10% Random | 10.0% | -51.95 | 0.0426 | 1.4308 | 0.8726 | 2.4939 |
| Standard GRU | Mean imputation | 10% Random | 10.0% | N/A | 0.6728 | 1.2024 | 0.8931 | 2.3548 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Random | 10.0% | -13.03 | 1.0254 | 1.5206 | 0.8614 | 2.3982 |
| Gaussian Naive Bayes | Forward-fill | 10% Random | 10.0% | -53.52 | 0.1421 | 1.4698 | 0.8689 | 2.5138 |
| Standard GRU | Forward-fill | 10% Random | 10.0% | N/A | 0.6651 | 1.1922 | 0.8938 | 2.3476 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Random | 10.0% | -2.16 | 0.9914 | 1.4945 | 0.8637 | 2.3820 |
| Static PC | Exact marginalisation | 20% Random | 20.0% | -5.27 | -1.8133 | **1.1814** | **0.8948** | 2.3664 |
| Gaussian Naive Bayes | Mean imputation | 20% Random | 20.0% | -50.38 | -0.0597 | 1.3919 | 0.8762 | 2.4793 |
| Standard GRU | Mean imputation | 20% Random | 20.0% | N/A | 0.6863 | 1.2195 | 0.8917 | 2.3707 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Random | 20.0% | -21.63 | 1.0688 | 1.5531 | 0.8586 | 2.4329 |
| Gaussian Naive Bayes | Forward-fill | 20% Random | 20.0% | -53.54 | 0.1429 | 1.4723 | 0.8687 | 2.5206 |
| Standard GRU | Forward-fill | 20% Random | 20.0% | N/A | 0.6719 | 1.2006 | 0.8932 | 2.3583 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Random | 20.0% | -2.92 | 0.9968 | 1.4996 | 0.8633 | 2.3942 |
| Static PC | Exact marginalisation | 30% Random | 30.0% | -5.40 | -1.8118 | **1.1804** | **0.8949** | 2.3710 |
| Gaussian Naive Bayes | Mean imputation | 30% Random | 30.0% | -48.77 | -0.1639 | 1.3517 | 0.8800 | 2.4628 |
| Standard GRU | Mean imputation | 30% Random | 30.0% | N/A | 0.6969 | 1.2334 | 0.8906 | 2.3866 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Random | 30.0% | -27.86 | 1.1044 | 1.5815 | 0.8562 | 2.4596 |
| Gaussian Naive Bayes | Forward-fill | 30% Random | 30.0% | -53.53 | 0.1439 | 1.4737 | 0.8686 | 2.5232 |
| Standard GRU | Forward-fill | 30% Random | 30.0% | N/A | 0.6801 | 1.2108 | 0.8924 | 2.3713 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Random | 30.0% | -3.63 | 1.0041 | 1.5083 | 0.8626 | 2.4130 |
| Static PC | Exact marginalisation | 10% Burst | 10.1% | -5.03 | -1.8140 | **1.1831** | **0.8946** | 2.3653 |
| Gaussian Naive Bayes | Mean imputation | 10% Burst | 10.1% | -51.94 | 0.0396 | 1.4224 | 0.8733 | 2.4859 |
| Standard GRU | Mean imputation | 10% Burst | 10.1% | N/A | 0.6623 | 1.1893 | 0.8941 | 2.3448 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Burst | 10.1% | -6.93 | 1.0203 | 1.5135 | 0.8622 | 2.4005 |
| Gaussian Naive Bayes | Forward-fill | 10% Burst | 10.1% | -53.51 | 0.1406 | 1.4689 | 0.8690 | 2.5150 |
| Standard GRU | Forward-fill | 10% Burst | 10.1% | N/A | 0.6667 | 1.1945 | 0.8937 | 2.3507 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Burst | 10.1% | -2.40 | 1.0002 | 1.5002 | 0.8632 | 2.3897 |
| Static PC | Exact marginalisation | 20% Burst | 20.1% | -5.15 | -1.8134 | **1.1806** | **0.8949** | 2.3664 |
| Gaussian Naive Bayes | Mean imputation | 20% Burst | 20.1% | -50.34 | -0.0639 | 1.3778 | 0.8775 | 2.4622 |
| Standard GRU | Mean imputation | 20% Burst | 20.1% | N/A | 0.6662 | 1.1944 | 0.8937 | 2.3596 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Burst | 20.1% | -11.61 | 1.0473 | 1.5294 | 0.8610 | 2.4256 |
| Gaussian Naive Bayes | Forward-fill | 20% Burst | 20.1% | -53.54 | 0.1419 | 1.4734 | 0.8687 | 2.5238 |
| Standard GRU | Forward-fill | 20% Burst | 20.1% | N/A | 0.6775 | 1.2081 | 0.8926 | 2.3746 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Burst | 20.1% | -3.14 | 1.0136 | 1.5126 | 0.8622 | 2.4155 |
| Static PC | Exact marginalisation | 30% Burst | 29.9% | -5.28 | -1.8118 | **1.1797** | **0.8950** | 2.3714 |
| Gaussian Naive Bayes | Mean imputation | 30% Burst | 29.9% | -48.74 | -0.1618 | 1.3417 | 0.8808 | 2.4488 |
| Standard GRU | Mean imputation | 30% Burst | 29.9% | N/A | 0.6667 | 1.1956 | 0.8936 | 2.3611 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Burst | 29.9% | -15.62 | 1.0703 | 1.5436 | 0.8599 | 2.4465 |
| Gaussian Naive Bayes | Forward-fill | 30% Burst | 29.9% | -53.62 | 0.1456 | 1.4784 | 0.8683 | 2.5344 |
| Standard GRU | Forward-fill | 30% Burst | 29.9% | N/A | 0.6832 | 1.2150 | 0.8920 | 2.3817 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Burst | 29.9% | -3.98 | 1.0194 | 1.5226 | 0.8614 | 2.4305 |

Bold marks the best MAE / MREC AUC within each masking regime. MAE and MREC score
each model's point forecast (the predictive median unless configured otherwise);
RMSE scores the expected prediction E[y | evidence].

## MAE per horizon (x 10^-4)

| Model | Strategy | Masking | k=1 | k=2 | k=3 | k=5 | k=10 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Unconditional (training) predictor | - | 0% (Clean) | 0.6625 | 0.8591 | 1.0306 | 1.3320 | 1.9560 |
| Static PC | Exact marginalisation | 0% (Clean) | 0.6672 | 0.8669 | 1.0409 | 1.3563 | 1.9914 |
| Gaussian Naive Bayes | Mean imputation | 0% (Clean) | 0.8648 | 1.0233 | 1.2726 | 1.6491 | 2.5307 |
| Standard GRU | Mean imputation | 0% (Clean) | 0.6631 | 0.8630 | 1.0449 | 1.3535 | 1.9961 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 0% (Clean) | 1.0604 | 1.2035 | 1.3395 | 1.6238 | 2.2168 |
| Gaussian Naive Bayes | Forward-fill | 0% (Clean) | 0.8648 | 1.0233 | 1.2726 | 1.6491 | 2.5307 |
| Standard GRU | Forward-fill | 0% (Clean) | 0.6631 | 0.8630 | 1.0449 | 1.3535 | 1.9961 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 0% (Clean) | 1.0604 | 1.2035 | 1.3395 | 1.6238 | 2.2168 |
| Static PC | Exact marginalisation | 10% Random | 0.6669 | 0.8659 | 1.0396 | 1.3543 | 1.9886 |
| Gaussian Naive Bayes | Mean imputation | 10% Random | 0.8290 | 0.9838 | 1.2438 | 1.6082 | 2.4892 |
| Standard GRU | Mean imputation | 10% Random | 0.6631 | 0.8634 | 1.0509 | 1.3787 | 2.0558 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Random | 1.0536 | 1.2256 | 1.3693 | 1.6693 | 2.2855 |
| Gaussian Naive Bayes | Forward-fill | 10% Random | 0.8646 | 1.0238 | 1.2734 | 1.6509 | 2.5363 |
| Standard GRU | Forward-fill | 10% Random | 0.6631 | 0.8636 | 1.0488 | 1.3647 | 2.0209 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Random | 1.0606 | 1.2047 | 1.3425 | 1.6304 | 2.2341 |
| Static PC | Exact marginalisation | 20% Random | 0.6662 | 0.8649 | 1.0387 | 1.3520 | 1.9852 |
| Gaussian Naive Bayes | Mean imputation | 20% Random | 0.7973 | 0.9505 | 1.2115 | 1.5660 | 2.4340 |
| Standard GRU | Mean imputation | 20% Random | 0.6631 | 0.8640 | 1.0571 | 1.4040 | 2.1093 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Random | 1.0559 | 1.2472 | 1.4019 | 1.7132 | 2.3472 |
| Gaussian Naive Bayes | Forward-fill | 20% Random | 0.8648 | 1.0245 | 1.2758 | 1.6562 | 2.5401 |
| Standard GRU | Forward-fill | 20% Random | 0.6631 | 0.8645 | 1.0534 | 1.3764 | 2.0458 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Random | 1.0615 | 1.2069 | 1.3464 | 1.6354 | 2.2477 |
| Static PC | Exact marginalisation | 30% Random | 0.6657 | 0.8645 | 1.0379 | 1.3503 | 1.9836 |
| Gaussian Naive Bayes | Mean imputation | 30% Random | 0.7627 | 0.9224 | 1.1742 | 1.5185 | 2.3806 |
| Standard GRU | Mean imputation | 30% Random | 0.6631 | 0.8641 | 1.0608 | 1.4227 | 2.1565 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Random | 1.0595 | 1.2654 | 1.4286 | 1.7467 | 2.4072 |
| Gaussian Naive Bayes | Forward-fill | 30% Random | 0.8653 | 1.0248 | 1.2769 | 1.6572 | 2.5444 |
| Standard GRU | Forward-fill | 30% Random | 0.6631 | 0.8652 | 1.0593 | 1.3890 | 2.0774 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Random | 1.0618 | 1.2088 | 1.3522 | 1.6467 | 2.2720 |
| Static PC | Exact marginalisation | 10% Burst | 0.6669 | 0.8664 | 1.0402 | 1.3541 | 1.9880 |
| Gaussian Naive Bayes | Mean imputation | 10% Burst | 0.8263 | 0.9811 | 1.2373 | 1.5967 | 2.4703 |
| Standard GRU | Mean imputation | 10% Burst | 0.6631 | 0.8627 | 1.0450 | 1.3595 | 2.0161 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 10% Burst | 1.0485 | 1.2104 | 1.3563 | 1.6628 | 2.2896 |
| Gaussian Naive Bayes | Forward-fill | 10% Burst | 0.8636 | 1.0211 | 1.2735 | 1.6519 | 2.5346 |
| Standard GRU | Forward-fill | 10% Burst | 0.6631 | 0.8636 | 1.0486 | 1.3672 | 2.0299 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 10% Burst | 1.0626 | 1.2080 | 1.3472 | 1.6373 | 2.2460 |
| Static PC | Exact marginalisation | 20% Burst | 0.6660 | 0.8649 | 1.0382 | 1.3503 | 1.9834 |
| Gaussian Naive Bayes | Mean imputation | 20% Burst | 0.7903 | 0.9487 | 1.1996 | 1.5423 | 2.4083 |
| Standard GRU | Mean imputation | 20% Burst | 0.6631 | 0.8626 | 1.0464 | 1.3666 | 2.0331 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 20% Burst | 1.0368 | 1.2164 | 1.3681 | 1.6960 | 2.3299 |
| Gaussian Naive Bayes | Forward-fill | 20% Burst | 0.8634 | 1.0192 | 1.2747 | 1.6579 | 2.5520 |
| Standard GRU | Forward-fill | 20% Burst | 0.6631 | 0.8643 | 1.0546 | 1.3861 | 2.0726 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 20% Burst | 1.0616 | 1.2108 | 1.3544 | 1.6566 | 2.2795 |
| Static PC | Exact marginalisation | 30% Burst | 0.6659 | 0.8648 | 1.0379 | 1.3486 | 1.9813 |
| Gaussian Naive Bayes | Mean imputation | 30% Burst | 0.7614 | 0.9248 | 1.1671 | 1.5009 | 2.3541 |
| Standard GRU | Mean imputation | 30% Burst | 0.6631 | 0.8622 | 1.0448 | 1.3661 | 2.0419 |
| GRU-GBN | Mean imputation (history) + exact GBN (current) | 30% Burst | 1.0294 | 1.2190 | 1.3774 | 1.7191 | 2.3729 |
| Gaussian Naive Bayes | Forward-fill | 30% Burst | 0.8652 | 1.0216 | 1.2800 | 1.6656 | 2.5596 |
| Standard GRU | Forward-fill | 30% Burst | 0.6632 | 0.8649 | 1.0595 | 1.3955 | 2.0919 |
| GRU-GBN | Forward-fill (history) + exact GBN (current) | 30% Burst | 1.0635 | 1.2170 | 1.3612 | 1.6662 | 2.3051 |
