"""Gaussian naive Bayes regressor over discretised targets (mean-imputed baseline).

Each horizon's target is cut into quantile bins that act as classes. With class
posteriors p(c | x) from a GaussianNB, the prediction is E[y | x] = sum_c p(c | x) ybar_c
and the predictive density is the mixture sum_c p(c | x) N(y; ybar_c, s_c^2).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.naive_bayes import GaussianNB

from ..metrics import mixture_interval_logprob, mixture_quantile


class NaiveBayesRegressor:
    def __init__(self, n_bins: int = 10, var_smoothing: float = 1e-3, min_std: float = 0.05):
        self.n_bins = n_bins
        self.var_smoothing = var_smoothing
        self.min_std = min_std  # same predictive-density resolution as the other models

    def fit(self, x: np.ndarray, y: np.ndarray) -> "NaiveBayesRegressor":
        self.models_, self.centers_, self.spreads_ = [], [], []
        for h in range(y.shape[1]):
            edges = np.unique(np.quantile(y[:, h], np.linspace(0, 1, self.n_bins + 1)[1:-1]))
            cls = np.digitize(y[:, h], edges)
            nb = GaussianNB(var_smoothing=self.var_smoothing).fit(x, cls)
            centers = np.array([y[cls == c, h].mean() for c in nb.classes_])
            spreads = np.array([max(y[cls == c, h].std(), self.min_std) for c in nb.classes_])
            self.models_.append(nb)
            self.centers_.append(centers)
            self.spreads_.append(spreads)
        return self

    def predict(self, x: np.ndarray):
        """Returns (mean, var, log p(x), median); log p(x) is averaged over the horizon models."""
        means, variances, logpx, medians = [], [], [], []
        for nb, mu, sd in zip(self.models_, self.centers_, self.spreads_):
            joint = nb.predict_joint_log_proba(x)  # (B, C) log p(x, c)
            lpx = logsumexp(joint, axis=1)
            post = np.exp(joint - lpx[:, None])
            m = post @ mu
            means.append(m)
            variances.append(post @ (sd ** 2 + mu ** 2) - m ** 2)
            logpx.append(lpx)
            w = torch.as_tensor(post)
            medians.append(mixture_quantile(w, torch.as_tensor(mu).expand_as(w),
                                            torch.as_tensor(sd).expand_as(w)).numpy())
        return (np.stack(means, 1), np.stack(variances, 1), np.mean(logpx, axis=0),
                np.stack(medians, 1))

    def interval_log_prob(self, x: np.ndarray, y: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """Per-horizon log P(|Y_h - y_h| <= delta_h | x), shape (B, H)."""
        out = []
        for h, (nb, mu, sd) in enumerate(zip(self.models_, self.centers_, self.spreads_)):
            w = torch.as_tensor(nb.predict_proba(x))
            out.append(mixture_interval_logprob(w, torch.as_tensor(mu).expand_as(w),
                                                torch.as_tensor(sd).expand_as(w),
                                                torch.as_tensor(y[:, h], dtype=w.dtype),
                                                float(delta[h])).numpy())
        return np.stack(out, 1)

    def cond_log_prob(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Sum over horizons of log p(y_h | x) under the class-mixture predictive density."""
        total = np.zeros(len(x))
        for h, (nb, mu, sd) in enumerate(zip(self.models_, self.centers_, self.spreads_)):
            log_post = nb.predict_log_proba(x)
            comp = -0.5 * (np.log(2 * np.pi * sd ** 2)[None, :]
                           + (y[:, h:h + 1] - mu[None, :]) ** 2 / sd[None, :] ** 2)
            total += logsumexp(log_post + comp, axis=1)
        return total
