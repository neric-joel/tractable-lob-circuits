"""Neural models of the medium milestone: DeepLOB and GRU classifiers, and the spectral GRU.

* :class:`DeepLOB` (Zhang, Zohren and Roberts, 2019): 1x2 strided convolutions pair the
  ask/bid entries of each level, 4x1 temporal convolutions, a 1x10 convolution over the
  levels, an inception module and a 64-unit LSTM, with one 3-class softmax head per horizon.
* :class:`GRUClassifier`: a discriminative time-domain GRU (2 layers, 128 units).
* :class:`SpectralGRU` (SRNN): a GRU over the Gaussian-window STFT frames of the context;
  after the context it runs ``n_out`` more steps on learned queries and emits the STFT
  frames of the future mid-price returns. Two layers, residual connections, dropout 0.1,
  real-valued [Re, Im] inputs.
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..stft import STFT


class Batcher:
    """Serves on-device (window, target) batches from a time-ordered array."""

    def __init__(self, x: np.ndarray, target: np.ndarray, idx: np.ndarray, window: int,
                 device, target_dtype=torch.float32, max_items: int | None = None, seed: int = 0):
        if max_items and len(idx) > max_items:
            idx = np.sort(np.random.default_rng(seed).choice(idx, max_items, replace=False))
        self.x = torch.as_tensor(x, dtype=torch.float32, device=device)
        self.target = torch.as_tensor(target, dtype=target_dtype, device=device)
        self.idx = torch.as_tensor(idx, device=device)
        self.offs = torch.arange(-window + 1, 1, device=device)

    def __len__(self) -> int:
        return len(self.idx)

    def batches(self, batch_size: int, shuffle: bool):
        n = len(self.idx)
        order = torch.randperm(n, device=self.idx.device) if shuffle else torch.arange(n, device=self.idx.device)
        for s in range(0, n, batch_size):
            t = self.idx[order[s:s + batch_size]]
            yield self.x[t[:, None] + self.offs], self.target[t]


# ----------------------------------------------------------------- classifiers
class MultiHorizonHead(nn.Module):
    def __init__(self, d_in: int, n_horizons: int, n_classes: int = 3):
        super().__init__()
        self.h, self.c = n_horizons, n_classes
        self.lin = nn.Linear(d_in, n_horizons * n_classes)

    def forward(self, z):
        return self.lin(z).view(-1, self.h, self.c)


def weighted_ce(logits: torch.Tensor, labels: torch.Tensor, class_weight: torch.Tensor) -> torch.Tensor:
    """Inverse-frequency weighted cross-entropy summed over horizons, averaged over samples."""
    lp = F.log_softmax(logits, -1)
    ll = torch.gather(lp, -1, labels[..., None]).squeeze(-1)
    w = class_weight[torch.arange(labels.shape[1], device=labels.device)[None], labels]
    return -(w * ll).sum(-1).mean()


class _ConvBlock(nn.Sequential):
    def __init__(self, c_in: int, kernel, stride, act):
        super().__init__(
            nn.Conv2d(c_in, 32, kernel, stride=stride), act(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1)), act(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, (4, 1)), act(), nn.BatchNorm2d(32))


class DeepLOB(nn.Module):
    """DeepLOB over windows whose first 40 inputs are the book (ask p, ask v, bid p, bid v) x 10."""

    def __init__(self, n_features: int = 41, n_horizons: int = 3, lstm_hidden: int = 64):
        super().__init__()
        leaky = lambda: nn.LeakyReLU(0.01)  # noqa: E731
        self.extra = n_features - 40
        self.conv1 = _ConvBlock(1, (1, 2), (1, 2), leaky)
        self.conv2 = _ConvBlock(32, (1, 2), (1, 2), nn.Tanh)
        self.conv3 = _ConvBlock(32, (1, 10), 1, leaky)
        self.inc1 = nn.Sequential(nn.Conv2d(32, 64, 1), leaky(), nn.BatchNorm2d(64),
                                  nn.Conv2d(64, 64, (3, 1), padding=(1, 0)), leaky(), nn.BatchNorm2d(64))
        self.inc2 = nn.Sequential(nn.Conv2d(32, 64, 1), leaky(), nn.BatchNorm2d(64),
                                  nn.Conv2d(64, 64, (5, 1), padding=(2, 0)), leaky(), nn.BatchNorm2d(64))
        self.inc3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=1, padding=(1, 0)),
                                  nn.Conv2d(32, 64, 1), leaky(), nn.BatchNorm2d(64))
        self.lstm = nn.LSTM(192 + self.extra, lstm_hidden, batch_first=True)
        self.head = MultiHorizonHead(lstm_hidden, n_horizons)

    def forward(self, w):
        t = w.shape[1]
        z = self.conv3(self.conv2(self.conv1(w[:, None, :, :40])))  # (B, 32, T', 1)
        z = torch.cat([self.inc1(z), self.inc2(z), self.inc3(z)], 1).squeeze(-1).transpose(1, 2)
        if self.extra:  # relative book: append the mid-price return the conv stack cannot see
            z = torch.cat([z, w[:, t - z.shape[1]:, 40:]], -1)
        out, _ = self.lstm(z)
        return self.head(out[:, -1])


class GRUClassifier(nn.Module):
    def __init__(self, n_features: int, n_horizons: int = 3, hidden: int = 128, layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, layers, batch_first=True)
        self.head = MultiHorizonHead(hidden, n_horizons)

    def forward(self, w):
        out, _ = self.gru(w)
        return self.head(out[:, -1])


# ------------------------------------------------------------- spectral GRU
class SpectralGRU(nn.Module):
    """SRNN: context channels (B, L, Cin) -> STFT frames of the future returns (B, n_out, nb, 2)."""

    def __init__(self, n_channels: int, stft: STFT, n_ctx_frames: int, n_out: int,
                 hidden: int = 128, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.stft, self.n_out = stft, n_out
        nb = stft.n_bins
        self.inp = nn.Linear(n_channels * nb * 2, hidden)
        self.cells = nn.ModuleList(nn.GRU(hidden, hidden, batch_first=True) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.queries = nn.Parameter(torch.zeros(n_out, hidden))
        self.out = nn.Linear(hidden, nb * 2)
        self.register_buffer("imag_mask", (~torch.as_tensor(
            [k == 0 or (stft.tw % 2 == 0 and k == nb - 1) for k in range(nb)])).float())

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        spec = self.stft(w.transpose(1, 2))  # (B, Cin, nF, nb, 2)
        z = self.inp(spec.permute(0, 2, 1, 3, 4).flatten(2))  # (B, nF, H)
        z = torch.cat([z, self.queries.expand(len(w), -1, -1)], 1)
        for cell in self.cells:
            out, _ = cell(z)
            z = z + self.drop(out)
        d = self.out(z[:, -self.n_out:]).unflatten(-1, (-1, 2))
        # DC / Nyquist coefficients are real
        return torch.stack([d[..., 0], d[..., 1] * self.imag_mask], -1)

    def path(self, w: torch.Tensor) -> torch.Tensor:
        return self.stft.inverse(self(w))


# --------------------------------------------------------------------- training
def fit(model: nn.Module, train: Batcher, val: Batcher, loss_fn, *, epochs: int = 10,
        batch_size: int = 256, lr: float = 1e-3, weight_decay: float = 1e-5, patience: int = 3,
        max_batches: int | None = None, val_metric=None, name: str = "model", log=print) -> list[dict]:
    """Adam with early stopping on the validation loss.

    ``loss_fn(model, w, target, progress)``; ``progress`` = fractional epochs completed.
    ``val_metric(model, w, target)`` returns a per-batch mean (default: ``loss_fn``).
    """
    val_metric = val_metric or (lambda m, w, y: loss_fn(m, w, y, float("inf")))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad, history = float("inf"), None, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        n_batches = min(-(-len(train) // batch_size), max_batches or 10 ** 9)
        for w, y in train.batches(batch_size, shuffle=True):
            loss = loss_fn(model, w, y, ep - 1 + nb / n_batches)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
            if nb >= n_batches:
                break
        model.eval()
        with torch.no_grad():
            tot_v, n_v = 0.0, 0
            for w, y in val.batches(2048, shuffle=False):
                tot_v += float(val_metric(model, w, y)) * len(w)
                n_v += len(w)
            vl = tot_v / max(n_v, 1)
        history.append({"epoch": ep, "train_loss": tot / nb, "val": vl, "seconds": time.time() - t0})
        log(f"[{name}] epoch {ep:02d} train {tot / nb:.4f} val {vl:.4f} ({time.time() - t0:.1f}s)")
        if math.isfinite(vl) and vl < best - 1e-6:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict_proba(model: nn.Module, x: np.ndarray, idx: np.ndarray, window: int, device,
                  batch_size: int = 2048) -> np.ndarray:
    """Class probabilities (N, H, C) for windows ending at ``idx``."""
    model.eval()
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    offs = torch.arange(-window + 1, 1, device=device)
    it = torch.as_tensor(idx, device=device)
    out = [F.softmax(model(xt[it[s:s + batch_size, None] + offs]), -1).cpu()
           for s in range(0, len(it), batch_size)]
    return torch.cat(out).double().numpy()
