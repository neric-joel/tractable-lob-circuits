import numpy as np
import pytest

from lobpc.masking import (Regime, burst_mask, forward_fill, make_mask, mean_impute,
                           parse_regimes, random_mask)


def _runs(col: np.ndarray) -> np.ndarray:
    d = np.diff(np.r_[0, col.astype(int), 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


@pytest.mark.parametrize("rate", [0.1, 0.3])
def test_random_mask_rate(rate):
    m = random_mask(200_000, 4, rate, np.random.default_rng(0))
    assert m.mean() == pytest.approx(rate, abs=0.005)


@pytest.mark.parametrize("rate", [0.1, 0.3])
def test_burst_mask_rate_and_burst_length(rate):
    m = burst_mask(300_000, 40, rate, np.random.default_rng(1), mean_burst=10, group="level")
    assert m.mean() == pytest.approx(rate, abs=0.02)
    runs = np.concatenate([_runs(m[:, j]) for j in range(0, 40, 4)])
    assert runs.mean() == pytest.approx(10, rel=0.1)
    # all four features of a level drop together
    assert np.array_equal(m[:, 0], m[:, 3]) and not np.array_equal(m[:, 0], m[:, 4])


def test_burst_levels_cover_the_raw_book():
    m = burst_mask(5000, 40, 0.2, np.random.default_rng(2), mean_burst=10, group="level")
    assert m.shape == (5000, 40)
    assert all(np.array_equal(m[:, 4 * l], m[:, 4 * l + j]) for l in range(10) for j in range(4))


def test_make_mask_reproducible_and_clean():
    r = Regime("burst", 0.2)
    assert np.array_equal(make_mask(r, 1000, 40, seed=3), make_mask(r, 1000, 40, seed=3))
    assert not make_mask(Regime("clean"), 1000, 40, seed=3).any()


def test_parse_regimes():
    rs = parse_regimes(["clean", "random-10", "burst-30"])
    assert [r.name for r in rs] == ["clean", "random-10", "burst-30"]
    assert rs[2].rate == pytest.approx(0.3)


def test_forward_fill_respects_blocks():
    x = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]], np.float32)
    mask = np.array([[False], [True], [True], [True], [False], [True]])
    seg = np.array([0, 0, 0, 1, 1, 1])
    out = forward_fill(x, mask, seg, fill=-9.0)
    assert out[:, 0].tolist() == [1.0, 1.0, 1.0, -9.0, 5.0, 5.0]


def test_mean_impute():
    x = np.ones((3, 2), np.float32)
    mask = np.array([[True, False], [False, False], [False, True]])
    out = mean_impute(x, mask, fill=np.array([0.5, -1.0], np.float32))
    assert out.tolist() == [[0.5, 1.0], [1.0, 1.0], [1.0, -1.0]]
