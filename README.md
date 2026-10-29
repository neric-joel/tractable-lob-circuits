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
* exact marginal likelihoods `log P(X_O)`, exact expected predictions
  `E[ΔP_{t+k} | X_O]`, and exact conditional likelihoods `log p(ΔP | X_O)` under
  missing features;
* a synthetic masking simulator (random and burst dropout);
* three baselines: GRU-GBN (a neural-PGM), mean-imputed Gaussian naive Bayes, and a
  standard GRU regressor;
* an evaluation pipeline reporting MAE, MREC AUC and likelihoods per masking regime.

## Method

### Data

[FI-2010](https://doi.org/10.1002/for.2543) (Ntakaris et al., 2018), no-auction
version with decimal-precision normalisation. Training data is days 1-7 (the anchored
`CF_7` split, with the last 10% held out for validation); testing is days 8-10.
Only the 40 raw book features are kept: ask/bid price and volume at 10 levels. Volumes
are divided by their training median and log-transformed, and every feature is
standardised with training statistics. Both transforms are elementwise, so they commute
with feature masking.

The files concatenate five stocks per day without identifiers. The stream is therefore
split into single-stock blocks at mid-price discontinuities, and neither targets nor
input windows ever cross a block boundary.

**Targets.** For horizons `k ∈ {1, 2, 3, 5, 10}` (snapshots), the smoothed relative
mid-price change used to define the FI-2010 labels:

```
y_t^k = ( mean(m_{t+1}, ..., m_{t+k}) - m_t ) / m_t,     m_t = (ask_1 + bid_1) / 2
```

The targets are continuous: the models forecast the return distribution, not FI-2010's
up/stationary/down classes. On the clean test stream, the return is essentially zero for
more than 70% of the one-step targets.

### Masking regimes

Masks are applied to the test stream only. All models are trained on clean data and
see the same mask.

* **Random dropout:** each feature value is missing independently with probability *p*.
* **Burst dropout:** a two-state Gilbert-Elliott loss channel per price level (all four
  features of a level drop together). The stationary loss rate is *p* and the mean
  burst length is 10 snapshots.

*p* ∈ {10%, 20%, 30%}, plus the clean stream.

### Static probabilistic circuit

`lobpc.models.StaticPC` builds a cirkit circuit over `(x, y)`: a random binary-tree
region graph, CP sum-product layers, and univariate Gaussian leaves (standard deviation
bounded in [0.05, 2]). Training maximises `log p(x, y) + λ log p(y | x)` with Adam;
both terms are exact. Because the circuit is smooth and decomposable:

* **Marginals:** `log P(X_O)` is the circuit output when each missing leaf is replaced by
  its integral (1).
* **Expected prediction:** with the targets also marginalised, the gradient of
  `log P(X_O)` with respect to each leaf's log-output is that leaf's posterior
  responsibility `r_l`. Every induced tree holds exactly one leaf per variable, so

  ```
  p(y_k | x_O) = Σ_l r_l N(y_k; μ_l, σ_l²)     (sum over the leaves of y_k)
  ```

  This gives the conditional mean and variance in closed form, from one forward and one
  backward pass.
* **Conditional likelihood:** `log p(y | x_O) = log P(X_O, y) - log P(X_O)`.

`tests/test_pc_exact.py` checks all three queries against brute-force numerical
integration.

### Baselines

| Model | Missing data |
| :--- | :--- |
| **GRU-GBN** | A GRU over the previous 9 snapshots generates a Gaussian Bayesian network over the current snapshot and the targets (linear-Gaussian CPDs). Missing current features are marginalised in closed form; the history is imputed (mean or forward fill). |
| **Gaussian naive Bayes** | Targets discretised into quantile bins (classes); `E[y \| x] = Σ_c p(c \| x) ȳ_c`. Inputs are imputed. |
| **Standard GRU** | Discriminative GRU regressor over a 10-snapshot window, trained with MSE. Inputs are imputed. |

### Metrics

* **MAE (× 10⁻⁴)** of the predicted mean return, averaged over horizons.
* **MREC AUC:** area under the Regression Error Characteristic curve on
  `[0, ε_max]`, normalised to [0, 1] and averaged over horizons. `ε_max` is the 99th
  percentile of `|y|` on the training set. Higher is better.
* **log P(X_O):** marginal log-likelihood of the observed features (nats/sample). It is
  exact for the PC; for the baselines it is computed on imputed inputs or conditioned
  on an imputed history.
* **Target NLL:** negative log-likelihood of the realised targets, in nats per horizon
  (standardised units).

## Repository layout

```
configs/baseline.yaml      experiment configuration
slurm/baseline.sbatch      batch script for a GPU node
src/lobpc/
  data.py                  FI-2010 loading, 10-level reduction, targets, windows
  download.py              fetches the four FI-2010 files used here
  masking.py               random / burst masks, mean and forward-fill imputation
  metrics.py               MAE, REC curve, MREC AUC, Gaussian NLL
  models/pc.py             static PC and its exact queries
  models/gnb.py            Gaussian naive Bayes regressor
  models/neural.py         GRU regressor and GRU-GBN
  experiment.py            end-to-end training and evaluation
  report.py                CSV / JSON / Markdown result tables
tests/                     unit, exactness and end-to-end smoke tests
results/                   result tables of the reported runs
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
`summary.json` and model checkpoints to its output directory.

## Results

See [`results/`](results/) for the tables of the reported runs.

## Roadmap

* **Medium:** an unrolled dynamic sum-product network with a predictive Whittle network
  on STFT coefficients, trained with the Whittle forecasting loss, with log-likelihood
  ratio scores for uncertainty, under 0-50% missingness.
* **Stretch:** online structure learning, joint MAP sequence completion under burst
  dropout, and GPU-compiled Whittle einsum networks for full 50-level books.

## References

* Choi, Vergari, Van den Broeck. *Probabilistic Circuits: A Unifying Framework for Tractable Probabilistic Models*, 2020.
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
