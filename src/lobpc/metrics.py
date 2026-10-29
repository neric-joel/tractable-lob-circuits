"""Evaluation metrics: MAE, Regression Error Characteristic (REC) curves and MREC AUC.

The REC curve (Bi & Bennett, 2003) plots, for each tolerance eps, the fraction of
predictions with absolute error <= eps. Its area over [0, eps_max], normalised by
eps_max, has the closed form mean(max(0, 1 - |e| / eps_max)); 1 is perfect. MREC is
that area averaged over the forecast horizons.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import ndtr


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


def _log_prob_mass(p):
    return np.log(np.clip(p, 1e-300, None))


def gaussian_interval_logprob(y, mean, sd, delta):
    """log P(|Y - y| <= delta) for Y ~ N(mean, sd^2)."""
    return _log_prob_mass(ndtr((y + delta - mean) / sd) - ndtr((y - delta - mean) / sd))


def laplace_interval_logprob(y, loc, scale, delta):
    """log P(|Y - y| <= delta) for Y ~ Laplace(loc, scale)."""
    def cdf(t):
        z = (t - loc) / scale
        return np.where(z < 0, 0.5 * np.exp(np.minimum(z, 0)), 1 - 0.5 * np.exp(-np.maximum(z, 0)))
    return _log_prob_mass(cdf(y + delta) - cdf(y - delta))


def empirical_interval_logprob(train: np.ndarray, y: np.ndarray, delta: float) -> np.ndarray:
    """log P(|Y - y| <= delta) under the (add-one smoothed) empirical training distribution."""
    s = np.sort(train)
    count = np.searchsorted(s, y + delta, side="right") - np.searchsorted(s, y - delta, side="left")
    return np.log((count + 1.0) / (len(s) + 2.0))


def mixture_interval_logprob(w: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor,
                             y: torch.Tensor, delta: float) -> torch.Tensor:
    """Row-wise log P(|Y - y| <= delta) for Gaussian mixtures (w, mu, sd of shape (B, M))."""
    y = y.unsqueeze(-1)
    p = (w * (torch.special.ndtr((y + delta - mu) / sd)
              - torch.special.ndtr((y - delta - mu) / sd))).sum(-1)
    return torch.log(p.clamp_min(1e-300))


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
