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
