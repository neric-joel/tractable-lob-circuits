"""Brute-force checks of the exact PC queries on a small circuit (quadrature on a grid)."""

import numpy as np
import pytest
import torch

from lobpc.models import StaticPC

GRID = np.linspace(-10, 10, 2001, dtype=np.float32)
DX = float(GRID[1] - GRID[0])


@pytest.fixture(scope="module")
def pc():
    model = StaticPC(num_x=3, num_y=1, num_units=4, seed=1)
    # Spread the leaves out so the conditional is non-trivial.
    rng = np.random.default_rng(0)
    model.init_means_from_data(rng.normal(size=(500, 4)).astype(np.float32) * 2.0)
    return model


def _joint_on_grid(pc, x_obs, miss_x, var):
    """log p(x_O, var = g) for all grid points g, other missing variables marginalised."""
    n = len(GRID)
    x = np.repeat(x_obs[None, :], n, 0).astype(np.float32)
    m = np.repeat(miss_x[None, :], n, 0)
    if var < pc.num_x:
        x[:, var] = GRID
        m[:, var] = False
        return pc.log_prob(x, m)
    y = GRID[:, None].astype(np.float32)
    return pc.log_prob(x, m, y)


def test_normalised(pc):
    x = np.zeros((4, 3), np.float32)
    assert np.allclose(pc.log_prob(x, np.ones((4, 3), bool)), 0.0, atol=1e-5)


def test_marginal_matches_quadrature(pc):
    x_obs = np.array([0.4, -1.0, 0.0], np.float32)
    miss = np.array([False, False, True])
    exact = pc.log_prob(x_obs[None], miss[None])[0]
    # integrate x2 numerically (target y marginalised analytically in both)
    lj = _joint_on_grid(pc, x_obs, miss, var=2)
    quad = np.log(np.exp(lj - lj.max()).sum() * DX) + lj.max()
    assert exact == pytest.approx(quad, abs=1e-4)


@pytest.mark.parametrize("miss", [[False, False, False], [False, True, False], [True, True, True]])
def test_expected_prediction_matches_quadrature(pc, miss):
    x_obs = np.array([0.4, -1.0, 1.5], np.float32)
    miss = np.array(miss)
    mean, var, logp, median = pc.predict(x_obs[None], miss[None])
    lj = _joint_on_grid(pc, x_obs, miss, var=3)
    w = np.exp(lj - lj.max())
    w /= w.sum()
    q_mean = float((w * GRID).sum())
    q_var = float((w * GRID ** 2).sum()) - q_mean ** 2
    q_median = float(np.interp(0.5, np.cumsum(w) - 0.5 * w, GRID))
    assert mean[0, 0] == pytest.approx(q_mean, abs=1e-4)
    assert var[0, 0] == pytest.approx(q_var, rel=1e-3, abs=1e-4)
    assert median[0, 0] == pytest.approx(q_median, abs=2e-3)
    assert logp[0] == pytest.approx(pc.log_prob(x_obs[None], miss[None])[0], abs=1e-5)


def test_interval_log_prob_matches_quadrature(pc):
    x_obs = np.array([0.4, -1.0, 1.5], np.float32)
    miss = np.array([False, True, False])
    lj = _joint_on_grid(pc, x_obs, miss, var=3)
    w = np.exp(lj - lj.max())
    w /= w.sum()
    cdf = np.cumsum(w) - 0.5 * w  # midpoint-rule CDF on the grid
    for y0, delta in [(0.0, 0.5), (1.3, 0.25)]:
        expected = np.interp(y0 + delta, GRID, cdf) - np.interp(y0 - delta, GRID, cdf)
        got = pc.interval_log_prob(x_obs[None], miss[None], np.array([[y0]], np.float32),
                                   np.array([delta]))
        assert np.exp(got[0, 0]) == pytest.approx(expected, abs=5e-4)


def test_conditional_density_integrates_to_one(pc):
    x_obs = np.array([0.4, -1.0, 1.5], np.float32)
    miss = np.array([False, True, False])
    n = len(GRID)
    lc = pc.cond_log_prob(np.repeat(x_obs[None], n, 0), np.repeat(miss[None], n, 0),
                          GRID[:, None].astype(np.float32))
    assert np.exp(lc).sum() * DX == pytest.approx(1.0, abs=1e-3)


def test_fit_improves_likelihood():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(4000, 1))
    data = np.concatenate([z + 0.1 * rng.normal(size=(4000, 3)), 2 * z], 1).astype(np.float32)
    model = StaticPC(num_x=3, num_y=1, num_units=4, seed=0)
    before = model.log_prob(data[:, :3], np.zeros((4000, 3), bool), data[:, 3:]).mean()
    model.fit(data[:3000], data[3000:], epochs=5, batch_size=256, lr=5e-2, log=lambda *_: None)
    after = model.log_prob(data[:, :3], np.zeros((4000, 3), bool), data[:, 3:]).mean()
    assert after > before
    mean, _, _, _ = model.predict(data[3000:, :3], np.zeros((1000, 3), bool))
    # the target is a deterministic function of the shared factor, so it should be predictable
    assert np.corrcoef(mean[:, 0], data[3000:, 3])[0, 1] > 0.8
    torch.set_grad_enabled(True)
