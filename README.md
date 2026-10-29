# Tractable LOB Circuits

Tractable probabilistic circuits for high-frequency limit order book (LOB) modeling
under asynchronous missing ticks.

Market data feeds drop packets, so LOB feature vectors arrive with missing entries. The
usual remedy, heuristic imputation (mean filling, forward filling), injects artificial
values into the model input. A smooth and decomposable probabilistic circuit (PC) does
not need imputation: missing variables are integrated out exactly, in a single pass
that is linear in the circuit size.

This repository contains the **baseline milestone** of the project:

* a static, smooth, decomposable PC with Gaussian leaves, built with
  [cirkit](https://github.com/april-tools/cirkit), over the 10-level FI-2010 book and
  the mid-price forecast targets;
* exact marginal likelihoods `log P(X_O)` and exact predictive distributions
  `p(ΔP_{t+k} | X_O)` (mean, variance, median, interval probabilities) under missing
  features;
* a synthetic masking simulator (random and burst dropout);
* three baselines: GRU-GBN (a neural-PGM), Gaussian naive Bayes, and a standard GRU
  regressor, each paired with mean imputation and forward filling;
* an evaluation pipeline reporting likelihoods, MAE, MREC AUC and RMSE per masking
  regime, with an unconditional reference in every regime.

## Results

The models are trained on clean FI-2010 days 1-7 and tested on 139,302 evaluation
samples from days 8-10, with features removed by the masking simulator. Forecasts cover
five horizons, and returns are in units of 10⁻⁴ (basis points). The full table,
including every imputation strategy and per-horizon errors, is in
[`results/baseline/results.md`](results/baseline/results.md); the run summary and the
validation-based model selection are in
[`results/baseline/summary.json`](results/baseline/summary.json).

| Model | Missing data | Masking | log P(X_O) | Target NLL | MAE | MREC AUC | RMSE of E[y] |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Unconditional (training distribution) | - | any | N/A | 2.274 | **1.1681** | **0.8960** | 2.401 |
| Static PC | exact marginalisation | 0% | -0.97 | **2.099** | 1.1868 | 0.8944 | 2.373 |
| Static PC | exact marginalisation | 30% random | -2.85 | **2.106** | 1.1809 | 0.8949 | 2.379 |
| Static PC | exact marginalisation | 30% burst | -2.71 | **2.106** | 1.1806 | 0.8949 | 2.378 |
| Standard GRU | - | 0% | N/A | 3.461 | 1.1864 | 0.8943 | **2.298** |
| Standard GRU | mean imputation | 30% random | N/A | 3.496 | 1.2329 | 0.8907 | 2.389 |
| Standard GRU | forward fill | 30% random | N/A | 3.479 | 1.2095 | 0.8925 | **2.344** |
| Standard GRU | mean imputation | 30% burst | N/A | 3.468 | 1.1959 | 0.8936 | **2.346** |
| GRU-GBN | - | 0% | -2.43 | 3.765 | 1.4540 | 0.8678 | 2.354 |
| GRU-GBN | mean imputation (history) | 30% random | -27.62 | 3.843 | 1.5537 | 0.8587 | 2.445 |
| GRU-GBN | forward fill (history) | 30% random | -4.04 | 3.781 | 1.4690 | 0.8666 | 2.394 |
| Gaussian naive Bayes | - | 0% | -53.52 | 3.343 | 1.4681 | 0.8691 | 2.511 |
| Gaussian naive Bayes | mean imputation | 30% random | -48.77 | 3.078 | 1.3517 | 0.8800 | 2.463 |

Bold marks the best value of each metric within a masking level. Lower is better for
NLL, MAE and RMSE; higher is better for MREC AUC.

Findings:

* **Calibrated predictive distribution.** The PC is the only model whose predictive
  distribution beats the empirical training distribution of the returns (target NLL
  2.10 vs. 2.27), and it does so in every regime. The Gaussian and Laplace predictives
  of the neural baselines (3.4-3.8) and naive Bayes (3.1-3.3) are worse than that
  reference. They cannot represent the point mass of unchanged mid-prices.
* **Robustness to missing features.** Missing features are integrated out exactly, so
  the PC barely changes from 0% to 30% missingness: NLL 2.099 → 2.106, RMSE +0.2%.
  Imputation-based models degrade more. At 30% random dropout, RMSE rises 4.0% (GRU)
  and 3.8% (GRU-GBN) with mean imputation, and 2.0% and 1.7% with forward filling.
  The GRU-GBN's likelihood of the observed features drops from -2.4 to -27.6 nats once
  its history is mean-imputed.
* **Point accuracy.** The GRU, which sees ten snapshots, gives the most accurate
  expected prediction in every regime (RMSE 2.30 clean). The single-snapshot PC
  improves on the unconditional mean (2.37 vs. 2.40) but not on the GRU. In absolute
  error, no model beats the unconditional median in any regime: about three quarters
  of one-step returns are zero, and the PC's median forecasts are close to, but
  slightly worse than, that constant. The PC's MAE shrinking toward 1.168 as features
  disappear reflects that, not better accuracy. Temporal circuits, the next milestone,
  target this gap.
* **Speed.** The PC answers marginal and predictive queries in about 7 µs per snapshot
  (batched, A100).

Model selection (region graph, input window, training weight, circuit size, leaf
floors) used the validation split only.

### Robustness across seeds

The configuration was re-run with three seeds. Each seed changes the model
initialisation, the structure-learning sample and the test masks. Re-running seed 0
reproduces the table above exactly. Mean ± standard deviation over the three runs, in
the layout of the project plan (full table in
[`results/baseline/seeds.md`](results/baseline/seeds.md)):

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

The conclusions hold across seeds:

* The PC has the lowest MAE and highest MREC AUC of the four models at 10/20/30%
  random and 20/30% burst dropout.
* At 10% burst it ties the mean-imputed GRU within one standard deviation (MAE
  1.1853 ± 0.0024 vs. 1.1874 ± 0.0026).
* On clean data the GRU is slightly better (1.1824 ± 0.0037 vs. 1.1876 ± 0.0028).
* The PC's target NLL stays between 2.106 and 2.112, below the empirical reference
  (2.274), in every regime.
* The GRU keeps the best RMSE in every regime.
* The unconditional median remains best in MAE throughout.

Caveat: the training file concatenates stocks and days without identifiers. Stock changes
  are detected from price discontinuities, but an overnight gap within the same stock
  smaller than 2% cannot be detected. This affects at most ten targets per missed
  boundary, a negligible fraction of the 229k training snapshots. The single-day test
  files split exactly into their five stocks.

## Method

### Data

[FI-2010](https://doi.org/10.1002/for.2543) (Ntakaris et al., 2018), no-auction
version with decimal-precision normalisation. Training data is days 1-7 (the anchored
`CF_7` split, with the last 10% held out for validation); testing is days 8-10.

The stream is split into single-stock blocks at mid-price discontinuities, and neither
targets nor input windows cross a block boundary.

**Features.** The dataset is reduced to the 10-level book: ask/bid price and volume at
each level. Because the five stocks trade at very different price levels, raw prices
hide the spread and the shape of the book once standardised. The book is therefore
expressed in a stationary form:

* prices become distances from the current mid-price in basis points;
* volumes are divided by their training median and log-transformed;
* one extra feature, the mid-price log-return since the previous snapshot, carries the
  short-term dynamics (41 features in total).

All features are standardised with training statistics. Masking is applied to these
features.

**Targets.** For horizons `k ∈ {1, 2, 3, 5, 10}` (snapshots), the smoothed relative
mid-price change:

```
y_t^k = ( mean(m_{t+1}, ..., m_{t+k}) - m_t ) / m_t,     m_t = (ask_1 + bid_1) / 2
```

The models forecast the full distribution of these continuous returns. Of the
one-step training targets, 75% lie within 0.1 bp of zero.

### Masking regimes

Masks are applied to the test stream only. All models are trained on clean data, and
every model sees the same mask.

* **Random dropout:** each feature value is missing independently with probability *p*.
* **Burst dropout:** a two-state Gilbert-Elliott loss channel per price level (all
  features of a level drop together; the mid-price return drops with level 1). The
  stationary loss rate is *p* and the mean burst length is 10 snapshots.

*p* ∈ {10%, 20%, 30%}, plus the clean stream.

### Static probabilistic circuit

`lobpc.models.StaticPC` builds a cirkit circuit over `(x, y)`:

* a Chow-Liu-tree region graph learned from a random sample of the training data;
* CP sum-product layers with 64 units;
* univariate Gaussian leaves, with standard deviations bounded in [0.05, 2] for
  features and [0.01, 2] for targets.

Training maximises `log p(x, y) + λ log p(y | x)` with Adam; both terms are exact.
Because the circuit is smooth and decomposable:

* **Marginals:** `log P(X_O)` is the circuit output when each missing leaf is replaced by
  its integral (1).
* **Predictive distribution:** with the targets also marginalised, the gradient of
  `log P(X_O)` with respect to each leaf's log-output is that leaf's posterior
  responsibility `r_l`. Every induced tree holds exactly one leaf per variable, so

  ```
  p(y_k | x_O) = Σ_l r_l N(y_k; μ_l, σ_l²)     (sum over the leaves of y_k)
  ```

  One forward and one backward pass give the conditional mean and variance in closed
  form. The median and interval probabilities come from this exact mixture CDF.
* **Conditional likelihood:** `log p(y | x_O) = log P(X_O, y) - log P(X_O)`.

`tests/test_pc_exact.py` checks all of these against brute-force numerical
integration.

### Baselines

| Model | Missing data |
| :--- | :--- |
| **GRU-GBN** | A GRU over the previous 9 snapshots generates a Gaussian Bayesian network over the current snapshot and the targets (linear-Gaussian CPDs). Missing current features are marginalised in closed form; the history is imputed (mean or forward fill). |
| **Gaussian naive Bayes** | Targets discretised into quantile bins (classes); the predictive density is the class-posterior mixture of per-bin Gaussians. Inputs are imputed. |
| **Standard GRU** | Discriminative GRU regressors over a 10-snapshot window: one trained with an L1 loss gives the median forecast (Laplace predictive), one trained with MSE gives the expected prediction. Inputs are imputed. |
| **Unconditional** | Ignores the features: training median and mean as forecasts, and the empirical training distribution as the predictive distribution. |

### Metrics

* **Target NLL:** `-log P(|Y - y| <= 0.1 bp)` per horizon, under each model's predictive
  distribution. An interval probability rather than a density value is comparable
  across models even though many returns are exactly zero.
* **MAE (× 10⁻⁴)** of each model's point forecast, averaged over horizons. The point
  forecast is the predictive median, the Bayes-optimal choice under absolute error.
* **MREC AUC:** area under the Regression Error Characteristic curve on
  `[0, ε_max]`, normalised to [0, 1] and averaged over horizons. `ε_max` is the 99th
  percentile of `|y|` on the training set.
* **RMSE of E[y]:** root mean squared error of the expected prediction.
* **log P(X_O):** log-likelihood of the observed features (nats/sample). It is exact for
  the PC. For naive Bayes it is computed on the imputed input; for GRU-GBN it covers the
  current snapshot given the (imputed) history.

## Repository layout

```
configs/baseline.yaml      experiment configuration (the reported run)
slurm/baseline.sbatch      batch script for a GPU node
src/lobpc/
  data.py                  FI-2010 loading, 10-level reduction, features, targets, windows
  download.py              fetches the four FI-2010 files used here
  masking.py               random / burst masks, mean and forward-fill imputation
  metrics.py               MAE, REC / MREC AUC, interval log-probabilities, mixture quantiles
  models/pc.py             static PC and its exact queries
  models/gnb.py            Gaussian naive Bayes regressor
  models/neural.py         GRU regressor and GRU-GBN
  experiment.py            end-to-end training and evaluation
  report.py                CSV / JSON / Markdown result tables
tests/                     unit, exactness and end-to-end smoke tests
results/baseline/          result tables and run summary of the reported run
```

## Usage

```bash
pip install -e ".[dev]"
python -m lobpc.download --out data/raw        # ~0.95 GB
python -m pytest                               # unit + exactness tests
python -m lobpc.experiment --config configs/baseline.yaml --data-dir data/raw --out runs/baseline
```

Config entries can be overridden from the command line, e.g.
`--set pc.num_units=32 rnn.epochs=10`.

On a Slurm cluster:

```bash
sbatch -A <account> -q <qos> -p <partition> slurm/baseline.sbatch
```

Each run writes `train.log`, `results.md`, `results.csv`, `results.json`,
`summary.json` and model checkpoints to its output directory. The reported run took
about 8 minutes on one A100.

## Roadmap

* **Medium:** an unrolled dynamic sum-product network with a predictive Whittle network
  on STFT coefficients, trained with the Whittle forecasting loss, with log-likelihood
  ratio scores for uncertainty, under 0-50% missingness.
* **Stretch:** online structure learning, joint MAP sequence completion under burst
  dropout, and GPU-compiled Whittle einsum networks for full 50-level books.

## References

* Choi, Vergari, Van den Broeck. *Probabilistic Circuits: A Unifying Framework for Tractable Probabilistic Models*, 2020.
* Khosravi et al. *On Tractable Computation of Expected Predictions*, NeurIPS 2019.
* Khosravi et al. *Handling Missing Data in Decision Trees: A Probabilistic Approach*, 2020.
* Dong, Amato, Gogate, Ruozzi. *A New Modeling Framework for Continuous, Sequential Domains*, AISTATS 2023.
* Melibari et al. *Dynamic Sum Product Networks for Tractable Inference on Sequence Data*, 2016.
* Ntakaris et al. *Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods*, Journal of Forecasting, 2018.
* Peharz et al. *Einsum Networks: Fast and Scalable Learning of Tractable Probabilistic Circuits*, 2020.
* Yu et al. *Predictive Whittle Networks for Time Series*, UAI 2022.
* Zhang, Zohren, Roberts. *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*, IEEE TSP, 2019.
* Bi, Bennett. *Regression Error Characteristic Curves*, ICML 2003.

## License

MIT, see [LICENSE](LICENSE).
