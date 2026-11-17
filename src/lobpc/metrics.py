"""Evaluation metrics: MAE, Regression Error Characteristic (REC) curves and MREC AUC.

The REC curve (Bi & Bennett, 2003) plots, for each tolerance eps, the fraction of
predictions with absolute error <= eps. Its area over [0, eps_max], normalised by
eps_max, has the closed form mean(max(0, 1 - |e| / eps_max)); 1 is perfect. MREC is
that area averaged over the forecast horizons.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import log_ndtr


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per-column mean absolute error."""
    return np.mean(np.abs(y_true - y_pred), axis=0)


def rec_curve(abs_err: np.ndarray, eps_max: float, n_points: int = 101):
    eps = np.linspace(0.0, eps_max, n_points)
    acc = (abs_err[None, :] <= eps[:, None]).mean(axis=1)
    return eps, acc


def rec_auc(y_true: np.ndarray, y_pred: np.ndarray, eps_max: np.ndarray) -> np.ndarray:
    """Per-column normalised REC area over [0, eps_max]."""
    err = np.abs(y_true - y_pred)
    return np.mean(np.clip(1.0 - err / eps_max, 0.0, None), axis=0)


def rec_eps_max(y_train: np.ndarray, q: float = 0.99) -> np.ndarray:
    """Per-horizon tolerance range: the q-quantile of |y| on the training targets."""
    return np.nanquantile(np.abs(y_train), q, axis=0)


def gaussian_nll(y: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Per-column average negative log-likelihood under N(mean, var)."""
    var = np.maximum(var, 1e-12)
    return np.mean(0.5 * (np.log(2 * np.pi * var) + (y - mean) ** 2 / var), axis=0)


# Interval probabilities are computed in log space so that targets far in a model's tails
# get a finite (very negative) log-probability instead of underflowing to log(0).

def _log_ndtr_diff(lo, hi, log_ndtr, expm1, log, where):
    """log(Phi(hi) - Phi(lo)) for hi > lo, mirrored into the lower tail for accuracy."""
    upper = lo > 0
    a, b = where(upper, -hi, lo), where(upper, -lo, hi)
    la, lb = log_ndtr(a), log_ndtr(b)
    return lb + log(-expm1(la - lb))


def gaussian_interval_logprob(y, mean, sd, delta):
    """log P(|Y - y| <= delta) for Y ~ N(mean, sd^2)."""
    lo, hi = (np.asarray(y - delta - mean, float) / sd, np.asarray(y + delta - mean, float) / sd)
    return _log_ndtr_diff(lo, hi, log_ndtr, np.expm1, np.log, np.where)


def laplace_interval_logprob(y, loc, scale, delta):
    """log P(|Y - y| <= delta) for Y ~ Laplace(loc, scale)."""
    lo = np.asarray(y - delta - loc, float) / scale
    hi = np.asarray(y + delta - loc, float) / scale
    width = np.log(-np.expm1(lo - hi))  # log(1 - exp(-(hi - lo)))
    below = np.log(0.5) + hi + width     # interval entirely left of the location
    above = np.log(0.5) - lo + width     # interval entirely right of the location
    inside = np.log(np.clip(1 - 0.5 * np.exp(-np.abs(hi)) - 0.5 * np.exp(-np.abs(lo)), 1e-300, None))
    return np.where(hi <= 0, below, np.where(lo >= 0, above, inside))


def empirical_interval_logprob(train: np.ndarray, y: np.ndarray, delta: float) -> np.ndarray:
    """log P(|Y - y| <= delta) under the (add-one smoothed) empirical training distribution."""
    s = np.sort(train)
    count = np.searchsorted(s, y + delta, side="right") - np.searchsorted(s, y - delta, side="left")
    return np.log((count + 1.0) / (len(s) + 2.0))


def mixture_interval_logprob(w: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor,
                             y: torch.Tensor, delta: float) -> torch.Tensor:
    """Row-wise log P(|Y - y| <= delta) for Gaussian mixtures (w, mu, sd of shape (B, M))."""
    w, mu, sd = w.double(), mu.double(), sd.double()
    y = y.double().unsqueeze(-1)
    log_comp = _log_ndtr_diff((y - delta - mu) / sd, (y + delta - mu) / sd,
                              torch.special.log_ndtr, torch.expm1, torch.log, torch.where)
    return torch.logsumexp(torch.log(w.clamp_min(0.0)) + log_comp, dim=-1)


def mixture_quantile(w: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor, q: float = 0.5,
                     iters: int = 60) -> torch.Tensor:
    """Row-wise q-quantile of Gaussian mixtures sum_m w[b, m] N(mu[b, m], sd[b, m]^2).

    Bisection on the exact mixture CDF; weights must sum to one per row.
    """
    lo = (mu - 10 * sd).min(dim=-1).values
    hi = (mu + 10 * sd).max(dim=-1).values
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        cdf = (w * torch.special.ndtr((mid.unsqueeze(-1) - mu) / sd)).sum(-1)
        below = cdf < q
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------ classification
def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> float:
    """Unweighted mean of the per-class F1 scores (classes absent from both count as 0)."""
    f1 = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        f1.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1))


def brier(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Multi-class Brier score: mean squared distance between proba and the one-hot label."""
    onehot = np.eye(proba.shape[-1])[y_true]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=-1)))


def ece(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    conf = proba.max(-1)
    correct = (proba.argmax(-1) == y_true).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    out = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def class_loglik(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Mean log P(true class) (the calibrated test log-likelihood of a classifier)."""
    p = np.take_along_axis(proba, y_true[..., None], -1)[..., 0]
    return float(np.mean(np.log(np.clip(p, 1e-12, None))))


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney statistic (ties count one half)."""
    from scipy.stats import rankdata

    pos = positive.astype(bool)
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
