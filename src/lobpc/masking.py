"""Synthetic feature-masking regimes and the imputation strategies used by the baselines.

Masks are boolean arrays over a stream of snapshots, shape (T, F), with True = missing.
They are drawn over the raw book entries (F = 40) and applied before any feature is
derived (see :func:`lobpc.data.masked_features`); the imputation helpers then work on the
resulting feature-level mask.

* Random dropout: every entry is dropped independently with probability ``rate``.
* Burst dropout: entries are dropped in contiguous runs over time, as produced by a
  two-state Gilbert-Elliott channel (a standard packet-loss model). Each group of
  features (one price level, a single feature, or the whole snapshot) runs its own chain
  with stationary loss ``rate`` and mean burst length ``mean_burst`` ticks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import LEVELS


@dataclass(frozen=True)
class Regime:
    kind: str  # "clean" | "random" | "burst"
    rate: float = 0.0

    @property
    def name(self) -> str:
        return "clean" if self.kind == "clean" else f"{self.kind}-{int(round(self.rate * 100))}"

    @property
    def label(self) -> str:
        if self.kind == "clean":
            return "0% (Clean)"
        return f"{int(round(self.rate * 100))}% {self.kind.capitalize()}"


def parse_regimes(spec: list[str]) -> list[Regime]:
    """Parse strings like ``clean``, ``random-10``, ``burst-30``."""
    out = []
    for s in spec:
        if s == "clean":
            out.append(Regime("clean"))
        else:
            kind, pct = s.split("-")
            out.append(Regime(kind, int(pct) / 100.0))
    return out


def random_mask(n_steps: int, n_features: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    return rng.random((n_steps, n_features)) < rate


def _gilbert_elliott(n_steps: int, rate: float, mean_burst: float,
                     rng: np.random.Generator) -> np.ndarray:
    """One binary loss process of length n_steps, built from alternating geometric runs."""
    if rate <= 0.0:
        return np.zeros(n_steps, dtype=bool)
    if rate >= 1.0:
        return np.ones(n_steps, dtype=bool)
    p_recover = 1.0 / mean_burst                      # P(bad -> good)
    p_fail = rate * p_recover / (1.0 - rate)          # P(good -> bad), gives stationary loss = rate
    out = np.zeros(n_steps, dtype=bool)
    bad = rng.random() < rate
    t = 0
    while t < n_steps:
        run = rng.geometric(p_recover if bad else p_fail)
        if bad:
            out[t:t + run] = True
        t += run
        bad = not bad
    return out


def feature_groups(n_features: int, group: str) -> list[np.ndarray]:
    if group == "feature":
        return [np.array([j]) for j in range(n_features)]
    if group == "level":
        # the four book entries of a price level (ask/bid price and volume) drop together
        return [np.arange(4 * lvl, 4 * lvl + 4) for lvl in range(LEVELS)]
    if group == "snapshot":
        return [np.arange(n_features)]
    raise ValueError(f"unknown burst group '{group}'")


def burst_mask(n_steps: int, n_features: int, rate: float, rng: np.random.Generator,
               mean_burst: float = 10.0, group: str = "level") -> np.ndarray:
    mask = np.zeros((n_steps, n_features), dtype=bool)
    for cols in feature_groups(n_features, group):
        mask[:, cols] = _gilbert_elliott(n_steps, rate, mean_burst, rng)[:, None]
    return mask


def make_mask(regime: Regime, n_steps: int, n_features: int, seed: int,
              mean_burst: float = 10.0, burst_group: str = "level") -> np.ndarray:
    rng = np.random.default_rng(seed)
    if regime.kind == "clean":
        return np.zeros((n_steps, n_features), dtype=bool)
    if regime.kind == "random":
        return random_mask(n_steps, n_features, regime.rate, rng)
    if regime.kind == "burst":
        return burst_mask(n_steps, n_features, regime.rate, rng, mean_burst, burst_group)
    raise ValueError(f"unknown regime kind '{regime.kind}'")


def mean_impute(x: np.ndarray, mask: np.ndarray, fill: np.ndarray | float = 0.0) -> np.ndarray:
    """Replace missing entries by ``fill`` (the training mean; 0 after standardisation)."""
    out = x.copy()
    fill_arr = np.broadcast_to(np.asarray(fill, dtype=x.dtype), x.shape)
    out[mask] = fill_arr[mask]
    return out


def forward_fill(x: np.ndarray, mask: np.ndarray, seg: np.ndarray,
                 fill: np.ndarray | float = 0.0) -> np.ndarray:
    """Carry the last observed value forward in time, never across block boundaries.

    Entries with no earlier observation in their block fall back to ``fill``.
    """
    n, f = x.shape
    idx = np.where(~mask, np.arange(n)[:, None], -1)
    idx = np.maximum.accumulate(idx, axis=0)
    block_start = np.r_[0, np.flatnonzero(np.diff(seg)) + 1]
    start_of_row = block_start[np.searchsorted(block_start, np.arange(n), side="right") - 1]
    stale = idx < start_of_row[:, None]
    out = x[np.clip(idx, 0, None), np.arange(f)[None, :]]
    fill_arr = np.broadcast_to(np.asarray(fill, dtype=x.dtype), x.shape)
    out = np.where(stale, fill_arr, out)
    return out.astype(x.dtype, copy=False)


def impute(x: np.ndarray, mask: np.ndarray, seg: np.ndarray, strategy: str) -> np.ndarray:
    if strategy == "mean":
        return mean_impute(x, mask)
    if strategy == "ffill":
        return forward_fill(x, mask, seg)
    raise ValueError(f"unknown imputation strategy '{strategy}'")
