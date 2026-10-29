"""FI-2010 loading, reduction to the 10-level LOB format, regression targets and windowing.

FI-2010 files are whitespace-separated text matrices of shape (149, N): one column per
snapshot. Rows 0-39 hold the raw 10-level book, ordered per level as
(ask price, ask volume, bid price, bid volume); rows 40-143 are hand-crafted features
(dropped here); rows 144-148 are the benchmark labels for horizons k = 1, 2, 3, 5, 10.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

LEVELS = 10
N_LOB = 4 * LEVELS
HORIZONS = (1, 2, 3, 5, 10)
LABEL_ROWS = slice(144, 149)

FEATURE_NAMES = [
    f"{side}_{kind}_{lvl}"
    for lvl in range(1, LEVELS + 1)
    for side, kind in (("ask", "price"), ("ask", "vol"), ("bid", "price"), ("bid", "vol"))
]
PRICE_COLS = np.array([i for i, n in enumerate(FEATURE_NAMES) if "price" in n])
ASK_PRICE_COLS = np.array([i for i, n in enumerate(FEATURE_NAMES) if n.startswith("ask_price")])
BID_PRICE_COLS = np.array([i for i, n in enumerate(FEATURE_NAMES) if n.startswith("bid_price")])
VOLUME_COLS = np.array([i for i, n in enumerate(FEATURE_NAMES) if "vol" in n])
N_FEATURES = {"raw": N_LOB, "relative": N_LOB + 1}

TRAIN_FILE = "Train_Dst_NoAuction_DecPre_CF_7.txt"
TEST_FILES = (
    "Test_Dst_NoAuction_DecPre_CF_7.txt",
    "Test_Dst_NoAuction_DecPre_CF_8.txt",
    "Test_Dst_NoAuction_DecPre_CF_9.txt",
)


def load_fi2010_file(path: str | Path, cache: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Load one FI-2010 text file, keeping only the 40 LOB rows and the 5 label rows.

    Returns:
        lob: float64 array (N, 40), snapshots in time order.
        labels: int array (N, 5), benchmark classes (1 up, 2 stationary, 3 down).
    """
    path = Path(path)
    cache_path = path.with_suffix(".lob.npz")
    if cache and cache_path.exists():
        with np.load(cache_path) as z:
            return z["lob"], z["labels"]
    import pandas as pd  # only needed to parse the raw text files

    raw = pd.read_csv(path, sep=r"\s+", header=None, dtype=np.float64).to_numpy()
    if raw.shape[0] != 149:
        raise ValueError(f"{path.name}: expected 149 rows, found {raw.shape[0]}")
    lob = np.ascontiguousarray(raw[:N_LOB].T)
    labels = raw[LABEL_ROWS].T.astype(np.int64)
    if cache:
        np.savez(cache_path, lob=lob, labels=labels)
    return lob, labels


def mid_price(lob: np.ndarray) -> np.ndarray:
    return 0.5 * (lob[:, 0] + lob[:, 2])


def segment_ids(lob: np.ndarray, jump_tol: float = 0.02) -> np.ndarray:
    """Split a concatenated FI-2010 stream into contiguous single-stock/day blocks.

    The files concatenate five stocks per day without identifiers, so a block boundary is
    declared wherever the mid-price jumps by more than ``jump_tol`` (relative) between
    consecutive snapshots, which never happens within a stock at this sampling rate.
    """
    mid = mid_price(lob)
    jumps = np.abs(np.diff(np.log(mid))) > jump_tol
    return np.concatenate([[0], np.cumsum(jumps)]).astype(np.int64)


def make_features(lob: np.ndarray, seg: np.ndarray, mode: str = "relative") -> np.ndarray:
    """Per-snapshot model inputs.

    * ``raw``: the 40 book values as given.
    * ``relative``: a stationary view of the same 10-level book. Prices become distances
      from the current mid in basis points (ask above, bid below), volumes are kept, and
      a 41st column holds the mid-price log-return since the previous snapshot (bps,
      0 at block starts). FI-2010 concatenates stocks whose price levels differ by orders
      of magnitude, so raw prices hide the spread and book shape after standardisation.
    """
    if mode == "raw":
        return lob.astype(np.float64, copy=True)
    if mode != "relative":
        raise ValueError(f"unknown feature mode '{mode}'")
    mid = mid_price(lob)[:, None]
    out = np.empty((len(lob), N_FEATURES["relative"]))
    out[:, ASK_PRICE_COLS] = (lob[:, ASK_PRICE_COLS] / mid - 1.0) * 1e4
    out[:, BID_PRICE_COLS] = (1.0 - lob[:, BID_PRICE_COLS] / mid) * 1e4
    out[:, VOLUME_COLS] = lob[:, VOLUME_COLS]
    dmid = np.r_[0.0, np.diff(np.log(mid[:, 0]))] * 1e4
    dmid[np.r_[True, np.diff(seg) != 0]] = 0.0
    out[:, N_LOB] = dmid
    return out


def _ffill_in_blocks(v: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Carry the last non-NaN value of v forward within each block (NaN before the first)."""
    n = len(v)
    idx = np.maximum.accumulate(np.where(np.isnan(v), -1, np.arange(n)))
    block_start = np.r_[0, np.flatnonzero(np.diff(seg)) + 1]
    start_of_row = block_start[np.searchsorted(block_start, np.arange(n), side="right") - 1]
    return np.where(idx >= start_of_row, v[np.clip(idx, 0, None)], np.nan)


def masked_features(lob: np.ndarray, seg: np.ndarray, raw_mask: np.ndarray,
                    mode: str = "relative") -> np.ndarray:
    """Model inputs as seen by a feed that lost the raw book entries ``raw_mask`` (N, 40).

    Masking is applied to the received book, before any feature is derived, so a derived
    feature never carries information about a missing entry. A price or volume is known
    only where it was received and the mid only where both best prices were. Relative
    prices are measured from the latest known mid of the block (the current one when both
    best prices arrived), and the mid return is known only when the mid is known at s and
    s - 1 (0 at a block start, as for clean data). Unknown entries are NaN. With nothing
    masked this equals :func:`make_features`.
    """
    book = np.where(raw_mask, np.nan, lob)
    if mode == "raw":
        return book
    if mode != "relative":
        raise ValueError(f"unknown feature mode '{mode}'")
    mid = 0.5 * (book[:, ASK_PRICE_COLS[0]] + book[:, BID_PRICE_COLS[0]])
    ref = _ffill_in_blocks(mid, seg)[:, None]
    out = np.empty((len(lob), N_FEATURES["relative"]))
    out[:, ASK_PRICE_COLS] = (book[:, ASK_PRICE_COLS] / ref - 1.0) * 1e4
    out[:, BID_PRICE_COLS] = (1.0 - book[:, BID_PRICE_COLS] / ref) * 1e4
    out[:, VOLUME_COLS] = book[:, VOLUME_COLS]
    dmid = np.r_[np.nan, np.diff(np.log(mid))] * 1e4
    start = np.r_[True, np.diff(seg) != 0]
    dmid[start] = np.where(np.isnan(mid[start]), np.nan, 0.0)
    out[:, N_LOB] = dmid
    return out


def smoothed_returns(mid: np.ndarray, seg: np.ndarray, horizons=HORIZONS) -> np.ndarray:
    """FI-2010 style targets: y_t^k = (mean(m_{t+1..t+k}) - m_t) / m_t, NaN past block ends."""
    n = len(mid)
    out = np.full((n, len(horizons)), np.nan)
    csum = np.concatenate([[0.0], np.cumsum(mid)])
    for j, k in enumerate(horizons):
        t = np.arange(n - k)
        future_mean = (csum[t + k + 1] - csum[t + 1]) / k
        valid = seg[t + k] == seg[t]
        out[t[valid], j] = (future_mean[valid] - mid[t[valid]]) / mid[t[valid]]
    return out


def returns_to_labels(y: np.ndarray, threshold: float = 0.002) -> np.ndarray:
    """Map returns to FI-2010 classes (1 up, 2 stationary, 3 down)."""
    lab = np.full(y.shape, 2, dtype=np.int64)
    lab[y > threshold] = 1
    lab[y < -threshold] = 3
    return lab


@dataclass
class Stream:
    """A time-ordered LOB stream with targets and block ids."""

    lob: np.ndarray  # (N, 40) raw book
    y: np.ndarray  # (N, H) raw returns, NaN where undefined
    seg: np.ndarray  # (N,) block id; windows and targets never cross blocks
    labels: np.ndarray  # (N, 5) benchmark classes

    def __len__(self) -> int:
        return len(self.lob)

    def slice(self, start: int, stop: int) -> "Stream":
        return Stream(self.lob[start:stop], self.y[start:stop], self.seg[start:stop],
                      self.labels[start:stop])


def build_stream(files: list[Path], horizons=HORIZONS) -> Stream:
    """Load and concatenate files; block ids are made unique across files."""
    lobs, ys, segs, labs = [], [], [], []
    offset = 0
    for f in files:
        lob, labels = load_fi2010_file(f)
        seg = segment_ids(lob) + offset
        offset = seg.max() + 1
        lobs.append(lob)
        ys.append(smoothed_returns(mid_price(lob), seg, horizons))
        segs.append(seg)
        labs.append(labels)
    return Stream(np.concatenate(lobs), np.concatenate(ys), np.concatenate(segs),
                  np.concatenate(labs))


def load_splits(data_dir: str | Path, val_fraction: float = 0.1, horizons=HORIZONS):
    """Train/validation from days 1-7 (validation = last fraction in time), test = days 8-10."""
    data_dir = Path(data_dir)
    train_full = build_stream([data_dir / TRAIN_FILE], horizons)
    cut = int(len(train_full) * (1.0 - val_fraction))
    # Separate the two parts so that no window or target straddles the cut.
    train_full.seg[cut:] += train_full.seg.max() + 1
    train_full.y[max(cut - max(horizons), 0):cut] = np.nan
    train, val = train_full.slice(0, cut), train_full.slice(cut, len(train_full))
    test = build_stream([data_dir / f for f in TEST_FILES], horizons)
    return train, val, test


class FeatureScaler:
    """Elementwise transform: log1p on volumes, then per-feature standardisation.

    Being elementwise, it commutes with feature masking (NaN stays NaN).
    """

    def fit(self, lob: np.ndarray) -> "FeatureScaler":
        # DecPre volumes are rescaled to ~1e-2, so divide by the training median first to
        # make the log compress their heavy right tail.
        self.vol_scale_ = np.nanmedian(lob[:, VOLUME_COLS], axis=0) + 1e-12
        z = self._pre(lob)
        self.mean_ = np.nanmean(z, axis=0)
        self.std_ = np.nanstd(z, axis=0) + 1e-8
        return self

    def _pre(self, lob: np.ndarray) -> np.ndarray:
        z = lob.astype(np.float64, copy=True)
        z[:, VOLUME_COLS] = np.log1p(np.clip(z[:, VOLUME_COLS], 0.0, None) / self.vol_scale_)
        return z

    def transform(self, lob: np.ndarray) -> np.ndarray:
        return ((self._pre(lob) - self.mean_) / self.std_).astype(np.float32)


class TargetScaler:
    def fit(self, y: np.ndarray) -> "TargetScaler":
        self.mean_ = np.nanmean(y, axis=0)
        self.std_ = np.nanstd(y, axis=0) + 1e-12
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return ((y - self.mean_) / self.std_).astype(np.float32)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return z * self.std_ + self.mean_

    def inverse_std(self, s: np.ndarray) -> np.ndarray:
        return s * self.std_


def valid_indices(stream: Stream, window: int) -> np.ndarray:
    """Time indices t whose window [t-window+1, t] lies in one block and whose targets exist."""
    t = np.arange(window - 1, len(stream))
    same_block = stream.seg[t - window + 1] == stream.seg[t]
    has_target = ~np.isnan(stream.y[t]).any(axis=1)
    return t[same_block & has_target]


def gather_windows(x: np.ndarray, idx: np.ndarray, window: int) -> np.ndarray:
    """Stack windows x[t-window+1 .. t] for each t in idx -> (len(idx), window, F)."""
    offs = np.arange(-window + 1, 1)
    return x[idx[:, None] + offs[None, :]]
