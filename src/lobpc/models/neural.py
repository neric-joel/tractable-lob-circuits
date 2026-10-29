"""Neural baselines: a standard GRU regressor and a GRU-GBN neural-PGM.

GRU-GBN follows the neural parameter-generation idea of Dong et al. (AISTATS 2023): a
GRU summarises the history and emits the parameters of a Gaussian Bayesian network over
the current snapshot x_t and the targets y_t. The network's DAG has the snapshot
features as roots and linear-Gaussian CPDs y_h | x_t ~ N(A_h(h) x_t + b_h(h), s_h(h)^2),
so missing entries of the *current* snapshot are marginalised in closed form, while the
history fed to the GRU has to be imputed.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class WindowBatcher:
    """Serves (window, target) batches gathered on-device from a time-ordered stream."""

    def __init__(self, x: np.ndarray, y: np.ndarray, idx: np.ndarray, window: int,
                 device: torch.device):
        self.x = torch.as_tensor(x, dtype=torch.float32, device=device)
        self.y = torch.as_tensor(np.nan_to_num(y), dtype=torch.float32, device=device)
        self.idx = torch.as_tensor(idx, device=device)
        self.offs = torch.arange(-window + 1, 1, device=device)

    def __len__(self) -> int:
        return len(self.idx)

    def batches(self, batch_size: int, shuffle: bool):
        n = len(self.idx)
        order = torch.randperm(n, device=self.idx.device) if shuffle else torch.arange(n, device=self.idx.device)
        for s in range(0, n, batch_size):
            t = self.idx[order[s:s + batch_size]]
            yield self.x[t[:, None] + self.offs], self.y[t]


class GRURegressor(nn.Module):
    """Discriminative point forecaster: window -> GRU -> MLP -> point forecast.

    ``loss="mse"`` targets the conditional mean, ``loss="l1"`` the conditional median.
    """

    def __init__(self, n_features: int, n_targets: int, hidden: int = 64, layers: int = 1,
                 dropout: float = 0.0, loss: str = "mse"):
        super().__init__()
        if loss not in ("mse", "l1"):
            raise ValueError(f"unknown loss '{loss}'")
        self.loss_name = loss
        self.gru = nn.GRU(n_features, hidden, layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_targets))

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(w)
        return self.head(out[:, -1])

    def loss(self, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pred = self(w)
        return F.l1_loss(pred, y) if self.loss_name == "l1" else F.mse_loss(pred, y)


class GRUGBN(nn.Module):
    """GRU over x_{t-W+1..t-1} generating a Gaussian Bayesian network over (x_t, y_t)."""

    def __init__(self, n_features: int, n_targets: int, hidden: int = 64, layers: int = 1,
                 min_std: float = 0.05):
        super().__init__()
        self.f, self.h, self.min_std = n_features, n_targets, min_std
        self.gru = nn.GRU(n_features, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, 2 * n_features + n_targets * n_features + 2 * n_targets)

    def params(self, hist: torch.Tensor):
        out, _ = self.gru(hist)
        p = self.head(out[:, -1])
        f, h = self.f, self.h
        mu_x, raw_sx, a, b, raw_sy = torch.split(p, [f, f, h * f, h, h], dim=1)
        sd_x = F.softplus(raw_sx) + self.min_std
        sd_y = F.softplus(raw_sy) + self.min_std
        return mu_x, sd_x, a.view(-1, h, f), b, sd_y

    def loss(self, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_t = w[:, -1]
        mu_x, sd_x, a, b, sd_y = self.params(w[:, :-1])
        nll_x = -Normal(mu_x, sd_x).log_prob(x_t).sum(-1)
        mean_y = torch.einsum("bhf,bf->bh", a, x_t) + b
        nll_y = -Normal(mean_y, sd_y).log_prob(y).sum(-1)
        return (nll_x + nll_y).mean()

    @torch.no_grad()
    def predict(self, hist: torch.Tensor, x_t: torch.Tensor, miss_t: torch.Tensor):
        """Exact GBN marginalisation of the missing current features (history as given).

        Returns (mean_y, var_y, log p(x_t,O | history)).
        """
        mu_x, sd_x, a, b, sd_y = self.params(hist)
        x_t = torch.nan_to_num(x_t)
        x_fill = torch.where(miss_t, mu_x, x_t)
        mean_y = torch.einsum("bhf,bf->bh", a, x_fill) + b
        var_extra = torch.einsum("bhf,bf->bh", a ** 2, torch.where(miss_t, sd_x ** 2, torch.zeros_like(sd_x)))
        var_y = sd_y ** 2 + var_extra
        logp_xo = (Normal(mu_x, sd_x).log_prob(x_t) * (~miss_t)).sum(-1)
        return mean_y, var_y, logp_xo


def fit_neural(model: nn.Module, train: WindowBatcher, val: WindowBatcher, *, epochs: int = 15,
               batch_size: int = 512, lr: float = 1e-3, weight_decay: float = 1e-5,
               patience: int = 3, name: str = "model", log=print) -> list[dict]:
    """Adam training on ``model.loss`` with early stopping on the validation loss."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad, history = float("inf"), None, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for w, y in train.batches(batch_size, shuffle=True):
            loss = model.loss(w, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([model.loss(w, y).item() for w, y in val.batches(8192, shuffle=False)]))
        history.append({"epoch": ep, "train_loss": tot / nb, "val_loss": vl,
                        "seconds": time.time() - t0})
        log(f"[{name}] epoch {ep:02d} train {tot / nb:.4f} val {vl:.4f} ({time.time() - t0:.1f}s)")
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history
