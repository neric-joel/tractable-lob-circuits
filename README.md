# Tractable LOB Circuits

Tractable probabilistic circuits for high-frequency limit order book (LOB) modeling
under asynchronous missing ticks.

Market data feeds drop packets, so LOB feature vectors arrive with missing entries. The
usual remedy, heuristic imputation (mean filling, forward filling), injects artificial
values into the model input. A smooth and decomposable probabilistic circuit (PC) does
not need imputation: missing variables are integrated out exactly, in a single pass
that is linear in the circuit size.

## Milestones

All three milestones of the project are on `main`. Each one builds on the previous one and
has its own write-up and result tables:

| Milestone | What it adds | Write-up | Results |
| :--- | :--- | :--- | :--- |
| **Baseline** | a static PC with exact marginalisation, three imputation-based baselines, random and burst masking | this file | [`results/baseline/`](results/baseline/) |
| **Medium** | an unrolled dynamic SPN (DSPN) and a predictive Whittle network (WEin, spectral GRU, WFLoss, LLRS), benchmarked against DeepLOB and a GRU under 0-50% dropout | [`MEDIUM.md`](MEDIUM.md) | [`results/medium/`](results/medium/) |
| **Stretch** | online structure learning of the DSPN under intraday regime shifts, two-phase joint MAP completion with a Whittle spectral prior, a GPU engine on 10-50 level books, and label-aware top networks | [`STRETCH.md`](STRETCH.md) | [`results/stretch/`](results/stretch/) |

The medium and stretch milestones were developed on the branches `medium-dspn-pwn` and
`stretch-online-map-gpu` and then merged into `main`.

Headline outcomes (details and caveats in each write-up):

* **Baseline:** the static PC has the best-calibrated predictive distribution of all models
  and degrades least under missing ticks (below).
* **Medium:** DeepLOB and the GRU reach Macro-F1 0.87 on clean data; the DSPN classifier stays
  at 0.38 in every regime, so the claim of beating the deep baselines is not met. The DSPN's
  exact conditional means are the best imputation for DeepLOB under burst dropout (0.625 vs.
  0.586 mean-imputed at 50%). The per-tick DSPN update takes 0.3 ms at p99.
* **Stretch:** online EM gains +5.5 nats/tick over the static DSPN on clean data (+3.6 to +3.8
  under 30% dropout); Strudel-style structure edits almost never pass a fair test. Two-phase
  MAP completion with the Whittle prior gives the lowest mid-price RMSE at every burst rate
  (2.68 vs. 3.64 bps for linear interpolation at 50%), while linear interpolation stays better
  for deeper levels and volumes. The compiled DSPN reads 4.6 GB/s on 50-level books; the WEin
  reaches 1.3 GB/s. A label-aware path head raises the DSPN's clean Macro-F1 from 0.38 to
  0.47, at some cost in calibration.

## Baseline milestone

The rest of this file describes the **baseline milestone**:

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
samples from days 8-10, with book entries removed by the masking simulator. Forecasts
cover five horizons, and returns are in units of 10⁻⁴ (basis points). The full table,
including every imputation strategy and per-horizon errors, is in
[`results/baseline/results.md`](results/baseline/results.md); the run summary and the
validation-based model selection are in
[`results/baseline/summary.json`](results/baseline/summary.json).

| Model | Missing data | Masking | log P(X_O) | Target NLL | MAE | MREC AUC | RMSE of E[y] |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Unconditional (training distribution) | - | any | N/A | 2.274 | **1.1681** | **0.8960** | 2.401 |
| Static PC | exact marginalisation | 0% | -0.97 | **2.099** | 1.1868 | 0.8944 | 2.373 |
| Static PC | exact marginalisation | 30% random | -5.04 | **2.118** | 1.1825 | 0.8948 | **2.385** |
| Static PC | exact marginalisation | 30% burst | -4.77 | **2.110** | 1.1808 | 0.8949 | **2.379** |
| Standard GRU | - | 0% | N/A | 3.461 | 1.1864 | 0.8943 | **2.298** |
| Standard GRU | mean imputation | 30% random | N/A | 3.504 | 1.2420 | 0.8900 | 2.419 |
| Standard GRU | forward fill | 30% random | N/A | 3.518 | 1.2566 | 0.8887 | 2.434 |
| Standard GRU | mean imputation | 30% burst | N/A | 3.478 | 1.2090 | 0.8926 | 2.381 |
| GRU-GBN | - | 0% | -2.43 | 3.765 | 1.4540 | 0.8678 | 2.354 |
| GRU-GBN | mean imputation (history) | 30% random | -29.82 | 3.862 | 1.5899 | 0.8555 | 2.499 |
| GRU-GBN | forward fill (history) | 30% random | -7.50 | 3.802 | 1.5185 | 0.8622 | 2.462 |
| Gaussian naive Bayes | - | 0% | -53.52 | 3.343 | 1.4681 | 0.8691 | 2.511 |
| Gaussian naive Bayes | mean imputation | 30% random | -48.92 | 3.085 | 1.3687 | 0.8786 | 2.503 |

Bold marks the best value of each metric within a masking level. Lower is better for
NLL, MAE and RMSE; higher is better for MREC AUC. At 30% masking, 31% of the model
inputs are unknown under random dropout (a lost best quote also hides the mid and its
return) and 30% under burst dropout.

Findings:

* **Calibrated predictive distribution.** The PC is the only model whose predictive
  distribution beats the empirical training distribution of the returns (target NLL
  2.10-2.12 vs. 2.27), and it does so in every regime. The Gaussian and Laplace
  predictives of the neural baselines (3.5-3.9) and naive Bayes (3.1-3.4) are worse
  than that reference. They cannot represent the point mass of unchanged mid-prices.
* **Robustness to missing data.** Missing inputs are integrated out exactly, so the PC
  barely changes from 0% to 30% missingness: NLL 2.099 → 2.118, RMSE +0.5%.
  Imputation-based models degrade more. At 30% random dropout, RMSE rises 5.3% (GRU)
  and 6.2% (GRU-GBN) with mean imputation, and 5.9% and 4.6% with forward filling.
  The GRU-GBN's likelihood of the observed features drops from -2.4 to -29.8 nats once
  its history is mean-imputed.
* **Point accuracy.** On clean data the GRU, which sees ten snapshots, gives the most
  accurate expected prediction (RMSE 2.30). Under 30% masking the single-snapshot PC
  has the best RMSE of all models (2.385 random, 2.379 burst). In absolute error, no
  model beats the unconditional median in any regime: about three quarters of one-step
  returns are zero, and the PC's median forecasts are close to, but slightly worse
  than, that constant. The PC's MAE shrinking toward 1.168 as inputs disappear reflects
  that, not better accuracy. The temporal circuits of the medium milestone target this gap.
* **Speed.** The PC answers marginal and predictive queries in about 7 µs per snapshot
  (batched, A100).

Model selection (region graph, input window, training weight, circuit size, leaf
floors) used the validation split only.

### Robustness across seeds

The configuration was re-run with three seeds. Each seed changes the model
initialisation, the structure-learning sample and the test masks. Mean ± standard
deviation over the three runs, in the layout of the project plan (full table in
[`results/baseline/seeds.md`](results/baseline/seeds.md)):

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

The conclusions hold across seeds:

* The PC has the lowest MAE and highest MREC AUC of the four models in every masked
  regime (10/20/30% random and burst). The smallest margin is at 10% burst: MAE
  1.1860 ± 0.0026 vs. 1.1928 ± 0.0036 for the mean-imputed GRU.
* On clean data the GRU is slightly better (1.1823 ± 0.0037 vs. 1.1876 ± 0.0028).
* The PC's target NLL stays between 2.106 and 2.123, below the empirical reference
  (2.274), in every regime.
* The GRU has the best RMSE on clean data, at 10% random and at 10-20% burst dropout;
  the PC has the best RMSE at 20-30% random and 30% burst dropout.
* The unconditional median remains best in MAE throughout.

Masking protocol: masks are applied to the raw book before the features are derived
(see [Masking regimes](#masking-regimes)). An earlier revision masked the derived
features instead. Because every relative price was measured from the true mid, the
observed prices still revealed a masked mid-price move (exactly, whenever a deeper
level was unchanged, which was the case for 89% of the test steps in which the mid
moved). The tables above use the corrected protocol; the clean results are unchanged.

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

All features are standardised with training statistics.

**Targets.** For horizons `k ∈ {1, 2, 3, 5, 10}` (snapshots), the smoothed relative
mid-price change:

```
y_t^k = ( mean(m_{t+1}, ..., m_{t+k}) - m_t ) / m_t,     m_t = (ask_1 + bid_1) / 2
```

The models forecast the full distribution of these continuous returns. Of the
one-step training targets, 75% lie within 0.1 bp of zero.

### Masking regimes

Masks are drawn over the 40 raw book entries of the test stream, as a feed that lost
those ticks would see them. All models are trained on clean data, and every model sees
the same mask.

* **Random dropout:** each book entry is missing independently with probability *p*.
* **Burst dropout:** a two-state Gilbert-Elliott loss channel per price level (the four
  entries of a level drop together). The stationary loss rate is *p* and the mean burst
  length is 10 snapshots.

*p* ∈ {10%, 20%, 30%}, plus the clean stream.

The features are then derived from the masked book (`lobpc.data.masked_features`), so
no input carries information about a missing entry:

* the mid is known only when both best prices arrived;
* the prices that did arrive are measured from the last known mid of the block, which is
  stale while a best price is missing;
* the mid-price return is known only when the mid is known at both snapshots;
* a received volume is used as is.

A lost best quote therefore also hides the mid return, and more model inputs are
unknown than book entries are missing (reported as "Inputs unknown").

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
configs/
  baseline.yaml            baseline run
  medium.yaml              medium run; medium_inject.yaml adds 1% bad ticks (WFLoss study)
  stretch.yaml             stretch studies
slurm/                     baseline / medium / stretch batch scripts for a GPU node
src/lobpc/
  data.py                  FI-2010 loading, 10-level reduction, features, targets, windows
  download.py              fetches the four FI-2010 files used here
  masking.py               random / burst masks, mean and forward-fill imputation
  metrics.py               MAE, REC / MREC AUC, interval log-probabilities, mixture quantiles
  models/pc.py             static PC and its exact queries                    (baseline)
  models/gnb.py            Gaussian naive Bayes regressor                     (baseline)
  models/neural.py         GRU regressor and GRU-GBN                          (baseline)
  experiment.py            baseline training and evaluation
  report.py, aggregate.py  baseline result tables and multi-seed aggregation
  models/dspn.py           unrolled template DSPN, structure learning         (medium)
  models/wein.py           Whittle einsum network with Cholesky leaves        (medium)
  models/deep.py           DeepLOB, GRU classifier, spectral GRU (SRNN)       (medium)
  stft.py, pwn.py          STFT / iSTFT, WFLoss, LLRS                         (medium)
  latency.py               per-tick update latency                            (medium)
  medium.py                medium runner; medium_report.py, medium_aggregate.py
  online.py                online EM, structure edits, drift detection        (stretch)
  completion.py            two-phase joint MAP completion                     (stretch)
  engine.py                eager / CUDA graph / torch.compile benchmarks      (stretch)
  label_heads.py           label-aware top networks                           (stretch)
  stretch.py               stretch runner
tests/                     unit, exactness and end-to-end smoke tests (90)
results/baseline/          baseline result tables and run summary
results/medium/            medium three-seed tables and WFLoss study
results/stretch/           online, completion, scaling and label-head tables
```

## Usage

```bash
pip install -e ".[dev]"
python -m lobpc.download --out data/raw        # ~0.95 GB
python -m pytest                               # 90 unit, exactness and smoke tests
python -m lobpc.experiment --config configs/baseline.yaml --data-dir data/raw --out runs/baseline
```

The medium and stretch runs are described in [`MEDIUM.md`](MEDIUM.md#usage) and
[`STRETCH.md`](STRETCH.md#usage).

Config entries can be overridden from the command line, e.g.
`--set pc.num_units=32 rnn.epochs=10`.

On a Slurm cluster:

```bash
sbatch -A <account> -q <qos> -p <partition> slurm/baseline.sbatch
```

Each run writes `train.log`, `results.md`, `results.csv`, `results.json`,
`summary.json` and model checkpoints to its output directory. The reported run took
about 8 minutes on one A100.

## References

* Cappé, Moulines. *Online Expectation-Maximization Algorithm for Latent Data Models*, JRSS B, 2009.
* Dang, Vergari, Van den Broeck. *Strudel: Learning Structured-Decomposable Probabilistic Circuits*, PGM 2020.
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

GPL-3.0-or-later, see [LICENSE](LICENSE). Copyright (c) 2026 Neric Joel Arul Joel Paulraj and Sujoy Pronoy Barua.
The project builds on [cirkit](https://github.com/april-tools/cirkit), which is licensed under GPL-3.0-or-later.
