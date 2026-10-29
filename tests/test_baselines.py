import numpy as np
import pytest
import torch

from lobpc.models import GRUGBN, GRURegressor, NaiveBayesRegressor, fit_neural
from lobpc.models.neural import WindowBatcher


def test_naive_bayes_regressor_tracks_signal():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(5000, 1))
    x = np.concatenate([y + 0.3 * rng.normal(size=(5000, 1)), rng.normal(size=(5000, 2))], 1)
    nb = NaiveBayesRegressor(n_bins=8).fit(x[:4000], y[:4000])
    mean, var, lpx, med = nb.predict(x[4000:])
    assert np.corrcoef(mean[:, 0], y[4000:, 0])[0, 1] > 0.8
    assert np.corrcoef(med[:, 0], y[4000:, 0])[0, 1] > 0.8
    assert (var > 0).all() and np.isfinite(lpx).all()
    assert np.isfinite(nb.cond_log_prob(x[4000:], y[4000:])).all()


def test_gbn_marginalisation_widens_variance():
    torch.manual_seed(0)
    m = GRUGBN(n_features=4, n_targets=2, hidden=8)
    hist = torch.randn(3, 5, 4)
    x_t = torch.randn(3, 4)
    none = torch.zeros(3, 4, dtype=torch.bool)
    some = none.clone()
    some[:, 1] = True
    mean0, var0, lp0 = m.predict(hist, x_t, none)
    mean1, var1, lp1 = m.predict(hist, x_t, some)
    assert (var1 >= var0 - 1e-6).all()
    assert torch.isfinite(lp1).all()
    # no missing values: mean equals the linear-Gaussian CPD mean
    mu, sd, a, b, sdy = m.params(hist)
    assert torch.allclose(mean0, torch.einsum("bhf,bf->bh", a, x_t) + b, atol=1e-5)


def _gru_l1(f, h, hidden):
    return GRURegressor(f, h, hidden=hidden, loss="l1")


@pytest.mark.parametrize("cls", [GRURegressor, _gru_l1, GRUGBN])
def test_neural_models_train(cls):
    rng = np.random.default_rng(0)
    n, f = 3000, 4
    x = rng.normal(size=(n, f)).astype(np.float32)
    y = np.zeros((n, 2), np.float32)
    y[1:, 0] = x[:-1, 0]  # target depends on the previous snapshot
    y[:, 1] = x[:, 1]
    idx = np.arange(5, n)
    dev = torch.device("cpu")
    tr = WindowBatcher(x, y, idx[:2400], 6, dev)
    va = WindowBatcher(x, y, idx[2400:], 6, dev)
    model = cls(f, 2, hidden=16)
    hist = fit_neural(model, tr, va, epochs=4, batch_size=128, lr=5e-3, log=lambda *_: None)
    assert hist[-1]["val_loss"] < hist[0]["train_loss"]
