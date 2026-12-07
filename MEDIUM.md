# Medium milestone: unrolled DSPN + predictive Whittle network on FI-2010

This file describes the medium milestone of the project, built on the baseline repository.
It was developed on branch `medium-dspn-pwn` and is now merged into `main`. It follows the
step-by-step guide in `Medium Milestone.pdf` (course material, not in the repository) and the
reference PWN implementation (ml-research/PWN, Yu et al., UAI 2022). Two tractable models are built,
connected and benchmarked against DeepLOB and a discriminative GRU under 0-50% random and
burst dropout:

* **Module A, time domain:** an unrolled dynamic sum-product network (DSPN, Melibari et al.,
  2016) over windows of T = 100 snapshots of the 41 relative book features.
* **Module B, spectral domain:** a predictive Whittle network (PWN). A Whittle einsum
  network (WEin) over Gaussian-window STFT coefficients of the mid-price returns, a
  spectral GRU (SRNN) forecaster trained with MSE or WFLoss, and the LLRS uncertainty score.

The two modules are linked as in Option A of the guide: when ticks are missing, the DSPN's
exact conditional means `E[x_M | x_O]` replace the missing context entries before the
STFT. The same imputation is also offered to DeepLOB and the GRU.

Results: [`results/medium/seeds.md`](results/medium/seeds.md) (mean ± sd over 3 seeds),
plus the per-run reports in `results/medium/`. A summary is at the end of this file.

## Pipeline

| Step of the guide | Where | What it does |
| :--- | :--- | :--- |
| 1. Data, STFT, masking | `data.py`, `stft.py`, `masking.py`, `medium.py` | FI-2010 NoAuction/DecPre, train days 1-7 (last 10% validation), test days 8-10; labels at 10/50/100 events; Gaussian-window STFT (T_w = 8, S = 4, sigma = 0.4) with exact overlap-add inverse; random (MCAR) and burst (Gilbert-Elliott, per price level) masks at 0-50% over the raw book, applied before features are derived |
| 2. Unrolled DSPN | `models/dspn.py` | bottom, template and top networks; K interface nodes; naive-Bayes product nodes over a learned partition of the slice variables; Algorithm 1 (factored start, K grows while validation likelihood improves) and Algorithms 2-3 (local search with GetPartition, scored against an equally fine-tuned incumbent); the five invariance conditions checked on the learned template and on unrolled copies |
| 3. Whittle PC | `models/wein.py` | EiNet-style einsum circuit (random binary trees, depth 3, 8 repetitions, K = 8) with bivariate Gaussian leaves on [Re, Im] in Cholesky form (Sigma = G G^T, 3 parameters); DC/Nyquist bins use the Re marginal; stochastic EM via autograd; exact CWLL `log p(x, y) - log p(x)` |
| 4. SRNN + WFLoss | `models/deep.py`, `pwn.py` | 2-layer GRU over STFT frames, residual links, dropout 0.1, [Re, Im] inputs; WFLoss exactly as in the guide (weights `l_norm^max - l_norm_i`, treated as constants, rescaled to mean 1), blended with MSE by a warm-up; the identical model trained with plain MSE as the ablation |
| 5. LLRS | `pwn.py` | per forecast step n: CWLL of the frame peaking nearest n with all other forecast frames marginalised, weighted by w(n), normalised by training-set bounds |
| 6. Baselines and benchmark | `models/deep.py`, `medium.py` | DeepLOB (1x2 / 4x1 / 1x10 convolutions, inception, 64-unit LSTM) and a 2x128 GRU, both with inverse-frequency weighted cross-entropy; fed mean-imputed, forward-filled or DSPN-imputed inputs; Macro-F1, accuracy, test log P(c\|x), Brier, ECE per regime |
| 7. Latency | `latency.py` | batch-size-1 per-tick DSPN update that caches the K interface values of the previous slice and evaluates one template slice; p50/p95/p99 over 10,000 ticks (PyTorch eager, `torch.compile` when available, NumPy) |

## How the DSPN handles missing ticks

A missing feature's Gaussian leaf is replaced by 1 (log-density 0). Because every sum node
is complete and every product node is decomposable, in the template and therefore in the
unrolled circuit, this integrates the feature out exactly. One forward pass, linear in the
circuit size, gives `log P(x_O)`. A backward pass gives the smoothed interface posteriors
and with them `E[x_{s,f} | x_O]`. Tests check this against numerical integration
(`tests/test_medium_circuits.py`).

The PWN works on spectra, and an STFT needs a complete signal. It therefore never sees
NaNs. Its context is filled either with the training mean (0 after standardisation) or
with the DSPN's exact conditional mean (Option A).

## Usage

```bash
pip install -e .[dev]
python -m pytest -q                                    # 59 tests at this milestone; 90 on main
python -m lobpc.medium --config configs/medium.yaml --data-dir data/raw --out runs/medium
python -m lobpc.medium_aggregate runs/seed0 runs/seed1 runs/seed2 --out results/medium
```

On a Slurm cluster: `sbatch -A <account> -q <qos> -p <partition> slurm/medium.sbatch --seed 0`
(set `LOBPC_PYTHON` to the environment's interpreter and `DATA_DIR` to the FI-2010 files).
`configs/medium_inject.yaml` repeats the run with 1% bad ticks (±10 sd) injected into the
training returns, for the WFLoss robustness study.

## Results (3 seeds, Sol A100, jobs 1846338 / 1846339 / 1846342)

34,466 test windows (every 4th of days 8-10). The full tables are in
[`results/medium/seeds.md`](results/medium/seeds.md); the WFLoss robustness study is in
[`results/medium/wfloss_inject.md`](results/medium/wfloss_inject.md).

| Checklist item (guide) | Status | Evidence |
| :--- | :--- | :--- |
| DSPN template invariance and exact marginalisation (leaves = 1) | met | all five conditions hold on every learned template; unrolled T = 1, 2, 3, 5 complete and decomposable; tests check marginals against numerical integration |
| STFT / iSTFT pipeline | met | Gaussian window, exact overlap-add inverse (tested) |
| WEin with Cholesky 2D Gaussian leaves, bounded l_norm weights for WFLoss | met | EM keeps G lower-triangular with diag > 0 (tested); WFLoss weights follow the guide's equation (tested) |
| Ablation WFLoss vs. MSE on outliers | done; effect small | clean-data MSE 3.5904 ± 0.0012 vs 3.5931 ± 0.0012; outlier-window MSE 12.142 vs 12.149; median AE 0.101 vs 0.104 bps. With 1% injected bad ticks: median AE −13%, MAE −1%, y^k MAE +3% |
| LLRS detects volatile windows | partly | AUROC 0.68 for the worst 10% of forecasts and 0.65 for outlier windows (clean); falls to 0.60 / 0.56 at 50% random dropout; no test forecast reaches LLRS >= 1 |
| Beat DeepLOB and GRU on Macro-F1 and test log-likelihood across 0-50% dropout | **not met** | DeepLOB/GRU: 0.87 clean, 0.32-0.44 at 50% random. The DSPN classifier stays at 0.38 ± 0.02 in every regime. It beats mean-imputed DeepLOB and GRU only at 50% random dropout and never beats forward fill. Its log P(c\|x) (−1.07) beats every baseline from 30% random dropout on, but not under burst dropout |
| Sub-millisecond per-tick update at batch 1 | met | p99 311 ± 62 µs (PyTorch eager), 221 ± 65 µs (NumPy) over 10,000 ticks; `torch.compile` unavailable on Sol (no working C++ toolchain) |

What the numbers say:

* **The DSPN is robust but not predictive of direction.** Its Macro-F1 does not move with
  missingness, which is exact marginalisation working as intended, but it sits only about
  0.05 above chance. FI-2010 direction labels are predicted from the recent trajectory, and
  a top-node posterior over K <= 64 interface states keeps little of it. Down-weighting the
  generative term (tried with weight 0.1) cost about 14 nats/tick of likelihood and did not
  improve the labels.
* **The DSPN's conditional means are the best imputation for burst dropout.** DeepLOB fed
  DSPN-imputed inputs reaches 0.625 ± 0.007 Macro-F1 at 50% burst dropout, vs 0.586 (mean)
  and 0.599 (forward fill). Its test log P(c|x) and ECE are also the best of the three at
  every burst rate. Under random dropout, forward fill keeps the higher Macro-F1. DSPN imputation gives
  DeepLOB the best log-likelihood up to 20%, and a better ECE than forward fill (but not
  than mean imputation) at every rate.
* **The exact likelihood degrades smoothly.** log P(x_O) per observed entry goes from
  −0.40 (clean) to −0.56 (50% random) and −0.55 (50% burst), monotone in the missing rate
  with no collapse.
* **The PWN's point forecasts are close to the zero forecast.** Mid-price returns at this
  resolution are mostly unpredictable: the SRNN's validation MSE barely moves after its
  first epoch, so it learns little beyond the mean. WFLoss is at best a mild regulariser. It gives a consistently lower median error
  and a slightly higher Macro-F1 when its forecasts are thresholded into classes (0.413 vs
  0.380 clean), but nowhere near the discriminative baselines.
* **Structure learning.** Algorithm 1 picked K = 64 for two seeds (the top of the grid and
  still improving, so a larger K might help) and K = 16 for one. Of the 18 local-search
  moves (6 per seed), 13 beat an equally fine-tuned incumbent. In the runs inspected, the
  margins were 0.01-0.05 nats/tick. Merging two features into a naive-Bayes block barely
  matters next to the number of interface nodes.

Earlier runs of this milestone (job 1843816, and the `v2`/`v3` runs) found two problems that
the final configuration fixes: local-search moves were accepted for the extra training
they got, and a learning rate shared with the final fit left the K search undertrained.
