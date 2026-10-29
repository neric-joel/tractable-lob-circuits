import numpy as np
import pytest

from lobpc.data import (N_FEATURES, Stream, gather_windows, make_features, masked_features,
                        returns_to_labels, segment_ids, smoothed_returns, valid_indices)
from lobpc.metrics import mae, rec_auc, rec_curve


def test_rec_auc_matches_curve_area():
    rng = np.random.default_rng(0)
    y, p = rng.normal(size=(5000, 1)), rng.normal(size=(5000, 1))
    eps, acc = rec_curve(np.abs(y - p)[:, 0], eps_max=2.0, n_points=20001)
    assert rec_auc(y, p, np.array([2.0]))[0] == pytest.approx(np.trapezoid(acc, eps) / 2.0, abs=1e-3)
    assert rec_auc(y, y, np.array([2.0]))[0] == pytest.approx(1.0)


def test_mae():
    assert mae(np.array([[1.0], [3.0]]), np.array([[2.0], [1.0]]))[0] == pytest.approx(1.5)


def test_segments_and_targets_do_not_cross_blocks():
    lob = np.zeros((8, 40))
    mids = np.array([10.0, 10.1, 10.2, 10.3, 20.0, 20.0, 20.2, 20.4])
    lob[:, 0], lob[:, 2] = mids + 0.01, mids - 0.01
    seg = segment_ids(lob)
    assert seg.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    y = smoothed_returns(mids, seg, horizons=(1, 2))
    assert y[0, 0] == pytest.approx(0.01)
    assert y[0, 1] == pytest.approx((10.15 - 10.0) / 10.0)
    assert np.isnan(y[3]).all() and np.isnan(y[2, 1])
    assert y[4, 1] == pytest.approx(0.005)


def test_relative_features():
    lob = np.zeros((3, 40))
    mids = np.array([10.0, 10.1, 20.0])
    for lvl in range(10):
        lob[:, 4 * lvl] = mids * (1 + 1e-4 * (lvl + 1))      # ask lvl+1 bps above mid
        lob[:, 4 * lvl + 2] = mids * (1 - 2e-4 * (lvl + 1))  # bid 2(lvl+1) bps below
        lob[:, 4 * lvl + 1] = lob[:, 4 * lvl + 3] = 5.0
    feats = make_features(lob, segment_ids(lob), "relative")
    assert feats.shape == (3, N_FEATURES["relative"])
    # distances are measured from the level-1 mid, so check the spreads they imply
    assert feats[0, 0] + feats[0, 2] == pytest.approx(3.0, rel=1e-3)
    assert feats[0, 36] + feats[0, 38] == pytest.approx(30.0, rel=1e-3)
    assert feats[0, 1] == 5.0
    assert feats[0, 40] == 0.0                                 # block start
    assert feats[1, 40] == pytest.approx(np.log(10.1 / 10.0) * 1e4, rel=1e-3)
    assert feats[2, 40] == 0.0                                 # new block: no return across it
    assert np.array_equal(make_features(lob, segment_ids(lob), "raw"), lob)


def _book(mids: np.ndarray) -> np.ndarray:
    """Book whose level-k prices sit k ticks of 0.01 from the best quotes, which straddle mid."""
    lob = np.zeros((len(mids), 40))
    for lvl in range(10):
        lob[:, 4 * lvl] = mids + 0.005 + 0.01 * lvl
        lob[:, 4 * lvl + 2] = mids - 0.005 - 0.01 * lvl
        lob[:, 4 * lvl + 1] = lob[:, 4 * lvl + 3] = 1.0 + lvl
    return lob


def test_masked_features_without_mask_equal_clean_features():
    lob = _book(np.array([10.0, 10.01, 10.02, 20.0, 20.01]))
    seg = segment_ids(lob)
    no_mask = np.zeros(lob.shape, bool)
    for mode in ("relative", "raw"):
        assert np.array_equal(masked_features(lob, seg, no_mask, mode), make_features(lob, seg, mode))


def test_missing_best_quote_hides_the_mid():
    """With one best price missing, nothing at that snapshot may reveal the current mid."""
    mids = np.array([10.0, 10.01, 10.02, 10.03])
    lob = _book(mids)
    seg = np.zeros(4, np.int64)
    mask = np.zeros(lob.shape, bool)
    mask[2, 0] = True  # best ask lost at s = 2
    f = masked_features(lob, seg, mask)
    assert np.isnan(f[2, 0]) and np.isnan(f[2, 40]) and np.isnan(f[3, 40])
    # the best bid and deeper prices are measured from the last known mid (s = 1) ...
    assert f[2, 2] == pytest.approx((1 - lob[2, 2] / mids[1]) * 1e4)
    assert f[2, 4] == pytest.approx((lob[2, 4] / mids[1] - 1) * 1e4)
    # ... so they differ from the clean features, which use the true mid at s = 2
    clean = make_features(lob, seg)
    assert abs(f[2, 4] - clean[2, 4]) > 1.0
    # volumes and the other snapshots are unaffected
    assert f[2, 1] == clean[2, 1]
    assert np.allclose(f[[0, 1]], clean[[0, 1]]) and np.allclose(f[3, :40], clean[3, :40])


def test_mid_unknown_from_block_start():
    lob = _book(np.array([10.0, 10.01, 10.02]))
    mask = np.zeros(lob.shape, bool)
    mask[0, 2] = True  # best bid lost at the first snapshot of the block
    f = masked_features(lob, np.zeros(3, np.int64), mask)
    assert np.isnan(f[0, :40:2]).all()        # no reference mid yet: every price unknown
    assert not np.isnan(f[0, 1:40:2]).any()   # volumes still arrive
    assert np.isnan(f[0, 40]) and np.isnan(f[1, 40]) and not np.isnan(f[2, 40])


def test_labels_from_returns():
    assert returns_to_labels(np.array([0.003, 0.0, -0.01])).tolist() == [1, 2, 3]


def test_windows():
    x = np.arange(10, dtype=np.float32)[:, None]
    y = np.zeros((10, 1))
    seg = np.array([0] * 5 + [1] * 5)
    s = Stream(np.zeros((10, 40)), y, seg, np.zeros((10, 5)))
    idx = valid_indices(s, window=3)
    assert idx.tolist() == [2, 3, 4, 7, 8, 9]
    w = gather_windows(x, idx, 3)
    assert w.shape == (6, 3, 1) and w[0, :, 0].tolist() == [0, 1, 2]
