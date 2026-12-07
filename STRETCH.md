# Stretch milestone: online structure learning, joint MAP completion, a GPU engine and label-aware top networks

This file describes the stretch goals of the project proposal (§3.3), built on top of the
medium milestone (see [`MEDIUM.md`](MEDIUM.md)). They were developed on branch
`stretch-online-map-gpu` and are now merged into `main`. The stretch milestone reuses the
medium milestone's template DSPN, WEin and STFT, and adds four studies on FI-2010
(NoAuction, DecPre; train days 1-7, test days 8-10): the three stretch goals, plus the
label-aware top network that Check-in 2 named as the remaining work on the DSPN classifier.

| §3.3 goal | Where | Study |
| :--- | :--- | :--- |
| Online structure learning (Strudel-style) under intraday regime shifts, without full retraining | `online.py` | prequential pass over the test days with online EM, structure edits and a windowed refit |
| Two-phase joint MAP completion (Dong et al., 2023) with STFT spectral coefficients (Yu et al., 2022) | `completion.py` | recovery of masked book entries under 30-70% burst and 50% random dropout |
| GPU execution engine via WEin / circuit compilation, 50-level books at multi-GB/s | `engine.py` | eager vs. CUDA graph vs. `torch.compile` on 10, 20 and 50 levels |
| Label-aware top network (Check-in 2) | `label_heads.py` | label leaves over the last L slices, and a regime mixture, vs. the medium last-slice head, 3 seeds |

Results: [`results/stretch/`](results/stretch/) (`online.md`, `completion.md`, `scaling.md`,
`labels.md`). The JSON with every number stays with the runs on Sol
(`~/CSE598-88876/stretch-lob/runs/`). A summary is at the end of this file.

## Methods

### Online adaptation (`online.py`)

The offline DSPN (K interface nodes, naive-Bayes slice networks, structure from Algorithms 1-3
of Melibari et al.) is trained on days 1-7 as in the medium milestone, here generatively on
windows of 50 snapshots of the 41 relative book features. The test stream is cut into
non-overlapping windows that never cross a stock block, grouped into chunks of 20 windows
(1,000 snapshots) in time order. Every learner scores a chunk before it updates on it, so
every number is out of sample.

* **Online EM.** The DSPN's expected sufficient statistics are those of a hidden-state model
  whose emissions are the slice networks: interface posteriors, pairwise posteriors for the
  template's sum nodes, and component posteriors inside each naive-Bayes block given its
  observed variables. A missing variable keeps its leaf at 1, so the E-step is exact under any
  mask. Running averages `S <- (1 - eta) S + eta S_chunk` (Cappé and Moulines, 2009) are
  followed by a closed-form M-step after every chunk. The statistics start from 4,000 training
  windows, so the first M-step stays close to the offline model. eta is chosen per regime on
  the validation stream (the last 10% of days 1-7) masked in the same way.
* **Online structure learning.** Strudel (Dang et al., 2020) grows a circuit with local,
  flow-guided edits. Here the edits act on the template, so every unrolled circuit stays
  smooth, decomposable and invariant (checked after every edit):
  * *split* the interface node with the most circuit flow (K -> K + 1), its two copies moved
    apart along the leading principal direction of the snapshots it explains;
  * *prune* a node whose flow fell below 0.2% (K -> K - 1);
  * *re-partition* the busiest node's product with GetPartition (Algorithms 2-3).

  Edit rounds run every 10 chunks and on a Page-Hinkley drift alarm. Each candidate gets three
  EM iterations on the recent buffer, shrunk halfway towards the long-run statistics. It is
  accepted only if, on the two most recent chunks (held out of that fit), its paired
  per-window gain exceeds 2 standard errors. The gain is measured against the better of the
  incumbent as it is and the incumbent refitted in exactly the same way.
* **Windowed refit** (reference). Every 10 chunks the offline model is refitted from scratch
  by 10 iterations of batch EM on the last 8 chunks. This is the "full retraining" that online
  learning is meant to avoid.
* **Controls.** The static model, and the static model after one closed-form M-step on the
  training statistics (it separates the effect of EM vs. Adam from adaptation).
* **Market conditions** of each chunk come from the clean test book, with thresholds from
  training chunks: *volatility spike* (realised volatility above the training 90th
  percentile), *low liquidity* (spread above the 90th or depth below the 10th percentile),
  *after stock switch* (up to 3 chunks after a new stock block starts), else *normal*.

### Joint MAP completion (`completion.py`)

Completion works on the raw 10-level book, so a masked entry is exactly one model variable
and no observed input is derived from a missing one. Within a window of 65 snapshots, prices
are in basis points from an anchor (the mid-price last known at the window's first snapshot,
from the lossy feed) and volumes are log1p(v / training median), then standardised. Training
windows use anchors from a simulated 50% burst feed, so train and test anchors are equally
stale. Models:

* a DSPN over the 40 book variables per slice (Algorithms 1-3, generative);
* a WEin over the Gaussian-window STFT (width 8, stride 4) of the window's 64 mid-price
  returns, i.e. 15 frames x 5 complex bins.

Two-phase inference (Dong, Amato, Gogate and Ruozzi, 2023):

1. *Local step-by-step MAP.* Walk forward. At each slice take the interface node and, in each
   of its blocks, the component with the highest posterior given the completed past and the
   observed entries; fill each missing entry with that component's mean. The completed slice
   is then treated as observed.
2. *Joint refinement.* Gradient ascent (Adam, 150 steps) of
   `log p_DSPN(x) + lambda * log p_WEin(STFT(r(x)))` over the missing entries only. Each window
   keeps its best iterate, so phase 2 never scores below phase 1. lambda is chosen on
   validation windows by mid-price RMSE.

Baselines: training mean, forward fill, linear interpolation (it uses later observations, as
smoothing does) and the DSPN's exact smoothed conditional mean `E[x_M | x_O]` (the medium
milestone's imputation). A further variant runs phase 2 from linear interpolation. Every
regime uses the same test windows.

### GPU engine (`engine.py`)

FI-2010 has 10 levels; levels 11-50 are synthesised by continuing each side's last price gap
with noise and drawing volumes from the level-10 volumes. Three workloads, float32 with a
float64 reference: (i) exact `log p(x_O)` of DSPN windows (T = 100, K = 32) under 30% random
dropout; (ii) a per-tick DSPN filter update for 4,096 streams at once; (iii) STFT of every
feature channel of a 32-snapshot window followed by the WEin log-likelihood over all
channel x frame x bin coefficients. Each runs eagerly, as a captured CUDA graph (one launch
per call, no compiler needed) and through `torch.compile` (Inductor/Triton; on Sol this needs
`module load gcc/13.4.0`). Throughput is GB/s of float32 model input.

### Label-aware top networks (`label_heads.py`)

The medium DSPN reads the labels from the posterior of the last slice's K interface nodes,
which forgets the recent trajectory quickly. Two top networks give the labels more of it.
Both keep the circuit smooth and decomposable, keep the five invariance conditions of the
template, and keep every query exact under missing ticks.

* **Path head (L slices).** The last L - 1 template copies are expanded in the top network:
  their interior sum nodes are split into one product per child, so the top network has a
  product for every path (z_{T-L+1}, ..., z_T) of interface nodes. Each product carries its own
  categorical label leaves. The label posterior is computed from the exact joint posterior of
  the last L interface nodes. It costs O(K^L) at the top and per streaming tick; L = 1 is the
  medium head.
* **Regime top network (R regimes).** The root mixes R regime circuits that share every slice
  network but have their own initial and template sum weights. This is one DSPN with R K
  interface nodes, block-diagonal template weights (a regime cannot change inside a window)
  and tied leaves. The regime posterior integrates the whole window, so the labels depend on
  the dynamics of the entire trajectory. It costs O(R K^2 + K C F) per tick.

The protocol is the medium milestone's: the same window ends (T = 100), every 4th test window,
labels at 10/50/100 events, the 11 masking regimes, and Macro-F1, test log P(c | x) and ECE.
For each seed one DSPN structure is learned (Algorithms 1-3, K up to 64). Each head starts
from it and gets the same hybrid training (generative weight 1 plus the weighted label term,
20 epochs, early stopping). Tests check the path posterior against brute-force enumeration
of all state sequences, the regime network against an explicit mixture of R DSPNs,
marginalisation against numerical integration, the symbolic validity of both top networks,
and streaming against batch posteriors.

## Usage

```bash
pip install -e .[dev]
python -m pytest -q                               # 90 tests
python -m lobpc.stretch online     --config configs/stretch.yaml --data-dir data/raw --out runs/online
python -m lobpc.stretch completion --config configs/stretch.yaml --data-dir data/raw --out runs/completion
python -m lobpc.stretch scaling    --config configs/stretch.yaml --data-dir data/raw --out runs/scaling
python -m lobpc.stretch labels     --config configs/stretch.yaml --data-dir data/raw --out runs/labels-s0 --seed 0
python -m lobpc.stretch labels-aggregate runs/labels-s0 runs/labels-s1 runs/labels-s2 --out results/stretch
```

On a Slurm cluster: `STUDY=online sbatch -A <account> -q <qos> -p <partition> slurm/stretch.sbatch`
(set `LOBPC_PYTHON`, `DATA_DIR`, and `COMPILER_MODULE` for `torch.compile`).

## Results (Sol A100-80GB)

Final runs: online job 2937793, completion 2937794, scaling 2937749 (one seed each); label
heads 2938975 / 2938976 / 2938977 (seeds 0-2). The full suite passes on the same nodes (90
tests, job 2938974). Full tables: [`online.md`](results/stretch/online.md),
[`completion.md`](results/stretch/completion.md), [`scaling.md`](results/stretch/scaling.md),
[`labels.md`](results/stretch/labels.md).

| §3.3 claim | Verdict | Evidence |
| :--- | :--- | :--- |
| Online structure learning responds to intraday regime shifts without full offline retraining | **partly met** | Online EM: +5.50 ± 1.34 nats/tick over the static DSPN on clean data (−17.84 → −12.34), +3.75 ± 0.83 at 30% random and +3.64 ± 0.81 at 30% burst dropout, for 10.6 ms per 1,000 ticks. Strudel-style topology edits almost never pass a fair test (0 of 73, 2 of 69, 1 of 63 candidates accepted) and add nothing over online EM (0.00, −0.09, −0.14 nats/tick). The windowed refit loses about 3 nats/tick to the static model |
| Two-phase joint MAP completion recovers missing ticks under severe burst dropout | **partly met** | With the WEin term, the two-phase scheme has the lowest mid-price error under every burst rate: RMSE 3.46 / 2.68 / 2.91 bps at 30 / 50 / 70%, vs 4.11 / 3.64 / 3.57 for linear interpolation (16-26% lower), and the lowest MAE. Linear interpolation is still best for deeper price levels and volumes, and for everything under 50% random dropout |
| GPU engine scales to 50-level streams at multi-GB/s | **met for the DSPN, not for the WEin** | At 50 levels, the compiled DSPN reads 4.56 GB/s of windows and 4.20 GB/s of per-tick updates (5.2 M ticks/s across 4,096 streams), 6.9x and 6.4x faster than eager. The WEin pipeline (STFT + circuit) reaches 1.27 GB/s of window input, i.e. 0.32 GB/s of new stream data. float32 error ≤ 1.7e-5 relative to float64 |
| Label-aware top network (Check-in 2) lifts the DSPN classifier | **partly met** | 3 seeds. Clean Macro-F1 rises from 0.379 ± 0.014 (last-slice head) to 0.444 ± 0.023 (path, L = 2), 0.465 ± 0.026 (path, L = 3) and 0.427 ± 0.010 (regime, R = 4). Test log P(c\|x) improves from −1.066 to −0.938, and the gain holds under every dropout regime. All circuits stay valid and exact. Calibration gets worse (ECE 0.052 → 0.079), the best head misses the 1 ms budget at K = 64, and every head stays far below DeepLOB on clean data (0.868) |

What the numbers say:

* **The model drifts, and online EM tracks it.** Most of the gain is adaptation, not a better
  optimiser. One closed-form M-step on the training statistics, with no adaptation, gains only
  +0.18 to +0.24 nats/tick. On the validation stream, which directly follows the training days,
  online EM gains just +0.4 to +0.6, so adapting to the masking itself explains little of the
  +3.6 to +5.5 on the test days. eta = 0.1 was chosen on validation in every regime; on the
  clean test stream it is also close to the best of the grid (0.05: +5.16, 0.2: +4.60).
* **Where it helps.** The gains are largest right after a stock switch (+7.0 clean, +4.5 to
  +4.7 masked), where the static model faces a stock whose book shape differs from the
  training mix. They are smaller in normal periods (+3.3 to +4.9) and not significant in
  low-liquidity chunks (+1.1 to +1.4 ± 0.8 to 1.2). Only one test chunk exceeded the
  training-based volatility threshold, so volatility spikes cannot be evaluated.
* **Topology changes do not pay.** Each candidate is compared against the incumbent refitted in
  exactly the same way and against the incumbent as it is, on two held-out chunks, with a
  2-standard-error margin. Under that test the split, prune and re-partition edits are almost
  always rejected. Online parameter learning carries the adaptation, which agrees with the
  medium milestone, where partition moves changed the likelihood by only 0.01-0.05 nats/tick.
  A first run that accepted edits on a single chunk, against a refitted control only, adopted
  many edits and ended *below* the static model: the refits overfit the recent buffer.
* **Full retraining on recent data is worse than not adapting.** Refitting from scratch on the
  last 8,000 ticks loses 2.9 to 3.2 nats/tick to the static model, and 7 to 11 nats/tick in
  low-liquidity periods. Online EM's long memory (shrinkage towards the running statistics)
  is what makes adaptation safe.
* **The spectral prior is what recovers the mid-price.** Phase 1 (local MAP) is close to the
  DSPN's exact smoothed conditional mean (mid RMSE 4.14 vs 3.99 bps at 50% burst). Phase 2 on
  the DSPN alone barely moves it (4.14), since phase 1 already sits near a mode. Adding the WEin
  likelihood of the completed mid path's STFT coefficients brings it to 2.68. The WEin couples
  the gap to the observed price path on both sides at the frequencies where returns
  concentrate. Starting phase 2 from linear interpolation is slightly better at 30% burst
  (3.22) and 50% random dropout (1.75 vs 1.85), and worse at 50% and 70% burst.
* **The DSPN is a poor model of the rest of the book.** Over all 20 price columns and the
  volumes, linear interpolation wins (price RMSE about 6.2 vs 7.2-7.6 bps; volume 0.33 vs 0.43). Joint
  refinement from linear interpolation even makes volumes worse, because the DSPN's density
  pulls them towards its component means. With K = 32 discrete interface states and
  conditionally independent leaves, the DSPN has no continuous memory of a level's own past
  value. Under random dropout the gaps are short, and interpolation beats every model.
* **Label-aware top networks help, but do not close the gap to DeepLOB.** Giving the labels the
  joint posterior of the last 2 or 3 interface nodes adds 0.065 and 0.086 Macro-F1 over the
  medium head on clean data (3 seeds). It also improves the label log-likelihood (−0.977 and
  −0.938 vs −1.066) and leaves the generative fit unchanged (log p(x_O) within 0.1 nats/tick).
  The gains survive dropout: path L = 3 keeps 0.453 at 50% random and 0.448 at 50% burst. On
  the same windows and masks, the medium milestone's deep baselines score 0.868 on clean data
  (DeepLOB). So the DSPN remains much weaker on clean labels.
  * Under 50% random dropout, path L = 3 (0.453 ± 0.021) is just above the best deep baseline,
    DeepLOB with forward fill (0.440 ± 0.008); the gap is within one standard deviation.
  * Its label log-likelihood beats every deep baseline from 20% random dropout on (−0.953 vs
    −0.964 at 20%; −0.976 vs −1.219 at 50%) and at 50% burst (−0.964 vs −0.994).
  * Under burst dropout DeepLOB stays far ahead on Macro-F1 at every rate (0.625 with DSPN
    imputation at 50% burst).
* **The regime top network is cheaper but weaker.** Mixing four regime circuits that share
  leaves but not transitions lifts clean Macro-F1 to 0.427 with the tightest spread over seeds
  (± 0.010) and the best calibration of the new heads (ECE 0.056). On the two K = 64 seeds,
  early stopping ended its training after 7 and 9 epochs, so it may be undertrained.
* **Latency is the price of a longer path.** Per-tick cost grows as K^L. At K = 64 (two of the
  three seeds):

  | Head | p99 eager | p99 compiled |
  | :--- | ---: | ---: |
  | last slice | 0.37 ms | 0.13-0.15 ms |
  | regime | 0.83-0.86 ms | 0.27-0.28 ms |
  | path L = 2 | 1.24-1.30 ms | 0.32-0.33 ms |
  | path L = 3 | 58 ms | 15 ms |

  Path L = 2 therefore fits the 1 ms budget only when compiled, and path L = 3 does not fit at
  all at K = 64. At K = 16 (the third seed), path L = 3 takes 1.16 ms eager and 0.26 ms
  compiled.
* **Calibration is the trade-off.** The path heads are more accurate but less calibrated than
  the medium head (ECE 0.076-0.106 vs 0.048-0.052); they remain better calibrated than
  mean-imputed DeepLOB at 50% random dropout (0.144).
* **Compilation, not launch overhead, is what matters on the GPU.** CUDA graphs give under 12%:
  the eager workloads are bound by the memory traffic of many separate elementwise kernels over
  the (ticks, K, C, F) leaf tensor, not by kernel launches. `torch.compile` fuses them and gives
  5-7x on the DSPN and 2.6-2.7x on the WEin. The compiled output differs from eager by at most
  3.9e-3 nats (DSPN) and 3.1e-2 nats (WEin, whose log-likelihoods are sums over up to 7,035
  coefficients). The WEin is slower because its leaf tensor is about 70 times larger than its
  input. More GB/s would need a fused leaf-plus-einsum kernel.

Caveats:

* The online, completion and scaling studies use a single seed and one mask draw per regime;
  the label heads use three seeds. The standard errors in `online.md` are batch means
  over blocks of 5 chunks; chunks are serially correlated, and these are still approximate.
* Levels 11-50 in the scaling study are synthetic.
* `segment_ids` (inherited from the baseline) detects stock switches as mid jumps above 2%.
* Masked features use the last known mid, so log-likelihoods compare learners within a regime
  only, never across regimes.
* The completion metrics are point estimates on masked entries. Prices and the mid are in bps
  from a window anchor; volumes are in log units.
* Earlier runs of this milestone (`runs/*-v1` on Sol) are superseded. They seeded the online
  statistics from 100 validation windows, accepted structure edits on one chunk, and selected
  lambda on a mixed-unit RMSE.
* The deep-baseline numbers quoted for the label heads come from the medium milestone's 3-seed
  run ([`results/medium/seeds.md`](results/medium/seeds.md)). It used the same test windows,
  the same seeds and identical masks (same mask seeds and masking code), but the baselines were
  not re-run for this milestone.
* Label-head latencies are averaged over seeds with different K in `labels.md`. The per-K
  figures above come from each seed's `labels.json` on Sol.
