# Online adaptation of the DSPN (prequential, test days 8-10)

Offline DSPN: K = 32 interface nodes, trained on days 1-7. 2783 non-overlapping test windows of 50 snapshots in 139 chunks of 20; each chunk is scored before the learner updates on it.

Online learners start from the expected statistics of 4000 training windows. The online-EM step size eta is chosen per regime on the validation stream masked the same way (prequential log p/tick; the static model's validation score shows how much of a gain is adaptation to the masking itself):

| Regime | static | eta=0.01 | eta=0.05 | eta=0.1 | eta=0.2 | eta=0.5 | chosen |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| clean | -17.7385 | -17.4255 | -17.2302 | -17.1872 | -17.2441 | -18.7321 | 0.1 |
| random-30 | -12.7325 | -12.5253 | -12.3585 | -12.3075 | -12.3441 | -13.3478 | 0.1 |
| burst-30 | -13.6584 | -13.3739 | -13.1085 | -13.0574 | -13.1099 | -14.4626 | 0.1 |

Standard errors are batch means over blocks of 5 chunks (chunk-level gains are serially correlated). Log-likelihoods compare learners within a regime only: masked features are different variables (relative prices use the last known mid).

## clean

| Learner | log p(x_O) / tick | gain over static (± se) | median gain | log p / observed entry | mean update (ms) | final K |
| :-- | --: | --: | --: | --: | --: | --: |
| static | -17.8430 | - | - | -0.4352 | - | 32 |
| static, EM-polished (control) | -17.5993 | +0.244 ± 0.150 | +0.195 | -0.4293 | - | 32 |
| online EM (eta=0.1) | -12.3449 | +5.498 ± 1.338 | +2.626 | -0.3011 | 10.6 | 32 |
| online structure | -12.3449 | +5.498 ± 1.338 | +2.626 | -0.3011 | 135.6 | 32 |
| windowed refit | -20.9978 | -3.155 ± 2.398 | -1.972 | -0.5121 | 11.4 | 32 |
| online EM (eta=0.01) | -15.2675 | +2.576 ± 0.489 | +1.497 | -0.3724 | 10.6 | 32 |
| online EM (eta=0.05) | -12.6833 | +5.160 ± 1.141 | +2.203 | -0.3093 | 10.6 | 32 |
| online EM (eta=0.2) | -13.2430 | +4.600 ± 1.605 | +1.907 | -0.3230 | 10.7 | 32 |
| online EM (eta=0.5) | -16.0654 | +1.778 ± 1.721 | +0.778 | -0.3918 | 10.7 | 32 |

Gain over static by market condition (mean ± se over chunks):

| Learner | after stock switch (n=62) | low liquidity (n=12) | normal (n=64) | volatility spike (n=1) |
| :-- | --: | --: | --: | --: |
| static, EM-polished (control) | +0.114 ± 0.235 | +0.216 ± 0.151 | +0.377 ± 0.142 | +0.080 ± nan |
| online EM (eta=0.1) | +6.982 ± 2.042 | +1.430 ± 1.237 | +4.914 ± 1.266 | -0.275 ± nan |
| online structure | +6.982 ± 2.042 | +1.430 ± 1.237 | +4.914 ± 1.266 | -0.275 ± nan |
| windowed refit | -2.504 ± 2.843 | -10.924 ± 2.823 | -2.378 ± 2.196 | +0.000 ± nan |
| online EM (eta=0.01) | +2.894 ± 0.773 | +0.963 ± 0.327 | +2.609 ± 0.586 | +0.076 ± nan |
| online EM (eta=0.05) | +6.591 ± 1.812 | +1.518 ± 1.058 | +4.538 ± 1.135 | -0.057 ± nan |
| online EM (eta=0.2) | +5.919 ± 2.544 | +0.464 ± 1.322 | +4.180 ± 1.368 | -0.694 ± nan |
| online EM (eta=0.5) | +1.755 ± 2.943 | -0.835 ± 1.722 | +2.348 ± 1.399 | -1.999 ± nan |

Structure: 29 edit rounds (16 triggered by drift alarms), 73 candidate edits, 0 accepted (paired gain > 2 se on the hold-out against both the refitted control and the incumbent), K 32 -> 32; template valid after all edits: True. Accepted: none.
Windowed refit: 13 refits, 0.11 s each on average.

## random-30

| Learner | log p(x_O) / tick | gain over static (± se) | median gain | log p / observed entry | mean update (ms) | final K |
| :-- | --: | --: | --: | --: | --: | --: |
| static | -14.0007 | - | - | -0.4957 | - | 32 |
| static, EM-polished (control) | -13.8146 | +0.186 ± 0.093 | +0.138 | -0.4891 | - | 32 |
| online EM (eta=0.1) | -10.2549 | +3.746 ± 0.834 | +2.200 | -0.3631 | 10.7 | 32 |
| online structure | -10.3452 | +3.656 ± 0.844 | +2.098 | -0.3663 | 126.7 | 32 |
| windowed refit | -16.9347 | -2.934 ± 1.760 | -1.374 | -0.5995 | 11.4 | 32 |

Gain over static by market condition (mean ± se over chunks):

| Learner | after stock switch (n=62) | low liquidity (n=12) | normal (n=64) | volatility spike (n=1) |
| :-- | --: | --: | --: | --: |
| static, EM-polished (control) | +0.109 ± 0.139 | +0.162 ± 0.106 | +0.266 ± 0.095 | +0.122 ± nan |
| online EM (eta=0.1) | +4.710 ± 1.267 | +1.112 ± 0.803 | +3.364 ± 0.806 | -0.015 ± nan |
| online structure | +4.531 ± 1.253 | +1.111 ± 0.701 | +3.342 ± 0.837 | -0.015 ± nan |
| windowed refit | -3.139 ± 2.082 | -7.480 ± 2.605 | -1.928 ± 1.818 | +0.000 ± nan |

Structure: 28 edit rounds (16 triggered by drift alarms), 69 candidate edits, 2 accepted (paired gain > 2 se on the hold-out against both the refitted control and the incumbent), K 32 -> 32; template valid after all edits: True. Accepted: chunk 28: split node 31 (flow 0.132); chunk 60: prune node 17 (flow 0.0002).
Windowed refit: 13 refits, 0.11 s each on average.

## burst-30

| Learner | log p(x_O) / tick | gain over static (± se) | median gain | log p / observed entry | mean update (ms) | final K |
| :-- | --: | --: | --: | --: | --: | --: |
| static | -14.7524 | - | - | -0.5155 | - | 32 |
| static, EM-polished (control) | -14.5739 | +0.179 ± 0.090 | +0.123 | -0.5092 | - | 32 |
| online EM (eta=0.1) | -11.1090 | +3.643 ± 0.807 | +2.285 | -0.3878 | 10.9 | 32 |
| online structure | -11.2441 | +3.508 ± 0.823 | +1.957 | -0.3924 | 117.3 | 31 |
| windowed refit | -17.8482 | -3.096 ± 1.495 | -1.673 | -0.6238 | 11.4 | 32 |

Gain over static by market condition (mean ± se over chunks):

| Learner | after stock switch (n=62) | low liquidity (n=12) | normal (n=64) | volatility spike (n=1) |
| :-- | --: | --: | --: | --: |
| static, EM-polished (control) | +0.109 ± 0.139 | +0.159 ± 0.096 | +0.252 ± 0.092 | +0.072 ± nan |
| online EM (eta=0.1) | +4.535 ± 1.181 | +1.259 ± 0.887 | +3.285 ± 0.772 | -0.066 ± nan |
| online structure | +4.434 ± 1.213 | +1.252 ± 0.907 | +3.091 ± 0.769 | -0.066 ± nan |
| windowed refit | -3.689 ± 1.809 | -7.297 ± 2.735 | -1.781 ± 1.622 | +0.000 ± nan |

Structure: 27 edit rounds (16 triggered by drift alarms), 63 candidate edits, 1 accepted (paired gain > 2 se on the hold-out against both the refitted control and the incumbent), K 32 -> 31; template valid after all edits: True. Accepted: chunk 60: prune node 17 (flow 0.0003).
Windowed refit: 13 refits, 0.11 s each on average.
