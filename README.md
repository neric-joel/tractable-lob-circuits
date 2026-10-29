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
  `p(ΔP_{t+k} | X_O)` (mean, variance, median, likelihood) under missing features;
* a synthetic masking simulator (random and burst dropout);
* three baselines: GRU-GBN (a neural-PGM), Gaussian naive Bayes, and a standard GRU
  regressor, each paired with mean imputation and forward filling;
* an evaluation pipeline reporting MAE, MREC AUC, RMSE and likelihoods per masking
  regime.

## Results

The models are trained on clean FI-2010 days 1-7 and tested on days 8-10 (139,302
snapshots) with features removed by the masking simulator. Forecasts cover five
horizons, and returns are in units of 10⁻⁴ (basis points). The full table, including
per-horizon errors, is in [`results/baseline/results.md`](results/baseline/results.md),
and the run summary in [`results/baseline/summary.json`](results/baseline/summary.json).

| Model | Missing data | Masking | log P(X_O) | Target NLL | MAE (×10⁻⁴) | MREC AUC |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Unconditional (training median) | - | 0% | N/A | N/A | **1.1681** | **0.8960** |
| Static PC | exact marginalisation | 0% | -4.83 | **-1.815** | 1.1845 | 0.8945 |
| Standard GRU | - | 0% | N/A | 0.659 | 1.1841 | 0.8945 |
| GRU-GBN | - | 0% | -1.47 | 0.986 | 1.4888 | 0.8641 |
| Gaussian naive Bayes | - | 0% | -53.52 | 0.141 | 1.4681 | 0.8691 |
| Static PC | exact marginalisation | 10% random | -5.07 | **-1.814** | **1.1831** | **0.8946** |
| Static PC | exact marginalisation | 30% random | -5.40 | **-1.812** | **1.1804** | **0.8949** |
| Standard GRU | forward fill | 30% random | N/A | 0.680 | 1.2108 | 0.8924 |
| Standard GRU | mean imputation | 30% random | N/A | 0.697 | 1.2334 | 0.8906 |
| GRU-GBN | forward fill (history) | 30% random | -3.63 | 1.004 | 1.5083 | 0.8626 |
| GRU-GBN | mean imputation (history) | 30% random | -27.86 | 1.104 | 1.5815 | 0.8562 |
| Gaussian naive Bayes | mean imputation | 30% random | -48.77 | -0.164 | 1.3517 | 0.8800 |
| Static PC | exact marginalisation | 30% burst | -5.28 | **-1.812** | **1.1797** | **0.8950** |
| Standard GRU | mean imputation | 30% burst | N/A | 0.667 | 1.1956 | 0.8936 |
| GRU-GBN | forward fill (history) | 30% burst | -3.98 | 1.019 | 1.5226 | 0.8614 |
| Gaussian naive Bayes | mean imputation | 30% burst | -48.74 | -0.162 | 1.3417 | 0.8808 |

Findings:

* **Robustness.** With features missing, the static PC has the lowest MAE and the
  highest MREC AUC of all models in every regime (10-30%, random and burst). Its errors
  stay flat from 0% to 30% missingness (MAE 1.1845 → 1.1804), because missing
  features are integrated out exactly. Imputation-based models degrade instead: with
  mean imputation at 30% random dropout, GRU MAE rises 4.2% and GRU-GBN MAE 6.2%.
* **Likelihoods.** `log P(X_O)` is computed exactly in a single pass. The GRU-GBN's
  likelihood of the observed features collapses from -1.5 to -27.9 nats once its
  history is mean-imputed, the "degraded" behaviour imputation produces. The PC has by
  far the best target NLL (-1.81 nats per horizon vs. +0.66 for the next best neural
  model), because its mixture predictive represents the point mass of unchanged
  mid-prices.
* **Point accuracy on clean data.** Short-horizon FI-2010 returns are hard to forecast
  in absolute error: about three quarters of the one-step returns are zero, and on clean
  test data no model beats the unconditional median in MAE. In RMSE of the expected
  prediction, the GRU (2.337) and the PC (2.363) both improve on the unconditional mean
  (2.401). A single static snapshot limits the PC here; the temporal models of the next
  milestone address that.
* **Speed.** The PC answers marginal and predictive queries in about 9 µs per snapshot
  (batched, A100), well below the sub-millisecond target.

Model selection used the validation split (the last 10% of training days) only; the
candidates and their validation scores are listed in `summary.json`.

## Method

### Data

[FI-2010](https://doi.org/10.1002/for.2543) (Ntakaris et al., 2018), no-auction
version with decimal-precision normalisation. Training data is days 1-7 (the anchored
`CF_7` split, with the last 10% held out for validation); testing is days 8-10.

The files concatenate five stocks per day without identifiers. The stream is therefore
split into single-stock blocks at mid-price discontinuities, and neither targets nor
input windows ever cross a block boundary.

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

Masks are applied to the test stream only. All models are trained on clean data and
see the same mask.

* **Random dropout:** each feature value is missing independently with probability *p*.
* **Burst dropout:** a two-state Gilbert-Elliott loss channel per price level (all
  features of a level drop together; the mid-price return drops with level 1). The
  stationary loss rate is *p* and the mean burst length is 10 snapshots.

*p* ∈ {10%, 20%, 30%}, plus the clean stream.

### Static probabilistic circuit

`lobpc.models.StaticPC` builds a cirkit circuit over `(x, y)`:

* a Chow-Liu-tree region graph learned from the training data;
* CP sum-product layers with 32 units;
* univariate Gaussian leaves, with standard deviations bounded in [0.05, 2] for
  features and [0.01, 2] for targets (sharp enough for the point mass of zero returns).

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
  form. The conditional median comes from bisection on this exact mixture CDF.
* **Conditional likelihood:** `log p(y | x_O) = log P(X_O, y) - log P(X_O)`.

`tests/test_pc_exact.py` checks all of these against brute-force numerical
integration.

### Baselines

| Model | Missing data |
| :--- | :--- |
| **GRU-GBN** | A GRU over the previous 9 snapshots generates a Gaussian Bayesian network over the current snapshot and the targets (linear-Gaussian CPDs). Missing current features are marginalised in closed form; the history is imputed (mean or forward fill). |
| **Gaussian naive Bayes** | Targets discretised into quantile bins (classes); the predictive density is the class-posterior mixture of per-bin Gaussians. Inputs are imputed. |
| **Standard GRU** | Discriminative GRU regressor over a 10-snapshot window, trained with an L1 loss (conditional median). Inputs are imputed. |

### Metrics

* **MAE (× 10⁻⁴)** of each model's point forecast, averaged over horizons. The point
  forecast is the predictive median, the Bayes-optimal choice under absolute error. It
  is exact for the PC and naive Bayes; it equals the mean for the Gaussian GRU-GBN; the
  standard GRU predicts it directly.
* **MREC AUC:** area under the Regression Error Characteristic curve on
  `[0, ε_max]`, normalised to [0, 1] and averaged over horizons. `ε_max` is the 99th
  percentile of `|y|` on the training set. Higher is better.
* **RMSE of E[y]:** root mean squared error of the expected prediction.
* **log P(X_O):** log-likelihood of the observed features (nats/sample). It is exact for
  the PC. For naive Bayes it is computed on the imputed input; for GRU-GBN it covers the
  current snapshot given the (imputed) history.
* **Target NLL:** negative log-likelihood of the realised targets, in nats per horizon
  (standardised units). The mixture predictives (PC and naive Bayes) share a 0.01 std
  floor on their target components; the GRU-GBN floor is 0.05, well below its fitted
  predictive standard deviations.

## Repository layout

```
configs/baseline.yaml      experiment configuration
slurm/baseline.sbatch      batch script for a GPU node
src/lobpc/
  data.py                  FI-2010 loading, 10-level reduction, features, targets, windows
  download.py              fetches the four FI-2010 files used here
  masking.py               random / burst masks, mean and forward-fill imputation
  metrics.py               MAE, REC curve, MREC AUC, Gaussian NLL, mixture quantiles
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
`--set pc.num_units=64 rnn.epochs=10`.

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
