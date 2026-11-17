"""Predictive Whittle network (Yu et al., UAI 2022) on FI-2010 mid-price returns.

* The **spectral forecaster** (SRNN, ``models.deep.SpectralGRU``) maps the STFT frames of
  the context channels to the STFT frames of the next ``Ty`` mid-price returns.
* The **Whittle PC** (``models.wein.WEin``) models the joint density of the STFT
  coefficients of the last ``n_ctx_pc`` context frames of the returns and of the ``n_out``
  forecast frames, so the conditional Whittle log-likelihood (CWLL) is exact:
  ``l(y | x) = log P(F_S(y), F_S(x)) - log P(F_S(x))``.

**WFLoss.** For a mini-batch of M forecasts with CWLLs ``l_i = l(yhat_i | x_i)``::

    l_max     = max_k l_k
    l_norm_i  = (l_i - l_max) / ( (1/M) sum_j (l_j - l_max) )         in [0, M]
    WFLoss    = (1/M) sum_i (y_i - yhat_i)^2 * (l_norm_max - l_norm_i),  l_norm_max = max_i l_norm_i

so the forecasts the Whittle PC finds least plausible (likely outliers) get the smallest
weight. The weights are constants for the gradient (otherwise the forecaster could lower
its loss by making bad forecasts implausible on purpose). With ``rescale`` they are also
divided by their batch mean, so WFLoss stays on the MSE scale (the mean of the raw weights
depends on the spread of the batch's likelihoods). Training blends
``(1 - beta) MSE + beta WFLoss`` with beta warmed up from 0 to 1.

**LLRS.** For forecast step n, let tau(n) be the forecast frame whose window peaks closest
to n and w(n) the window weight of n in it. With ``l_tau(n)`` the CWLL of that frame alone
(all other forecast frames marginalised exactly) and training-set bounds of the same
quantity on ground-truth pairs::

    lambda_LR(n)   = max_k l(y^k | x^k) - w(n) l_tau(n)
    lambda_LR^max  = max_k l(y^k | x^k) - min_k l(y^k | x^k)
    LLRS(n)        = sqrt( |lambda_LR(n)| / lambda_LR^max )

LLRS < 1 is inside the range seen in training; >= 1 is as implausible as (or worse than)
the worst training forecast.
"""

from __future__ import annotations

import numpy as np
import torch

from .models.wein import WEin
from .stft import STFT, real_bins


# ----------------------------------------------------------------------- WFLoss
def wf_weights(cwll: torch.Tensor, rescale: bool = True) -> torch.Tensor:
    l = cwll.detach().double()
    num = l - l.max()
    den = num.mean()
    if den.abs() < 1e-12:  # every forecast equally plausible: plain MSE
        return torch.ones_like(cwll)
    lnorm = num / den
    w = lnorm.max() - lnorm
    if rescale:
        w = w / w.mean().clamp_min(1e-12)
    return w.to(cwll.dtype)


def wf_loss(se: torch.Tensor, cwll: torch.Tensor, rescale: bool = True) -> torch.Tensor:
    """WFLoss for per-sample squared errors ``se`` (M,) and forecast CWLLs (M,)."""
    return (se * wf_weights(cwll, rescale)).mean()


def warmup_beta(progress: float, warmup_epochs: float) -> float:
    if warmup_epochs <= 0:
        return 1.0
    return float(min(1.0, max(progress, 0.0) / warmup_epochs))


# ------------------------------------------------------------------ Whittle input
class WhittleLayout:
    """Variables of the Whittle PC: (frame, bin) pairs of the last context and forecast frames."""

    def __init__(self, stft: STFT, n_ctx_pc: int, n_out: int):
        self.stft, self.n_ctx_pc, self.n_out = stft, n_ctx_pc, n_out
        nb = stft.n_bins
        self.n_vars = (n_ctx_pc + n_out) * nb
        self.real_vars = real_bins(stft.tw).repeat(n_ctx_pc + n_out)
        self.target = torch.zeros(self.n_vars, dtype=torch.bool)
        self.target[n_ctx_pc * nb:] = True

    def frame_target(self, tau: int) -> torch.Tensor:
        """Mask of the variables of forecast frame tau."""
        nb = self.stft.n_bins
        m = torch.zeros(self.n_vars, dtype=torch.bool)
        s = (self.n_ctx_pc + tau) * nb
        m[s:s + nb] = True
        return m

    def assemble(self, ctx_frames: torch.Tensor, fut_frames: torch.Tensor) -> torch.Tensor:
        """(B, nF_ctx, nb, 2) and (B, n_out, nb, 2) -> (B, V, 2)."""
        d = torch.cat([ctx_frames[:, -self.n_ctx_pc:], fut_frames], 1)
        return d.flatten(1, 2)


def future_from_signal(stft: STFT, fut: torch.Tensor) -> torch.Tensor:
    return stft(fut)


# ---------------------------------------------------------------------- CWLL
@torch.no_grad()
def cwll(pc: WEin, layout: WhittleLayout, ctx_frames, fut_frames) -> torch.Tensor:
    d = layout.assemble(ctx_frames, fut_frames)
    return pc.cond_log_prob(d, layout.target.to(d.device))


@torch.no_grad()
def frame_cwll(pc: WEin, layout: WhittleLayout, ctx_frames, fut_frames) -> torch.Tensor:
    """CWLL of each forecast frame alone (other forecast frames marginalised): (B, n_out)."""
    d = layout.assemble(ctx_frames, fut_frames)
    dev = d.device
    others = layout.target.to(dev)
    out = []
    joint_ctx = pc.log_prob(d, others.expand(len(d), -1))  # log p(x_ctx)
    for tau in range(layout.n_out):
        keep = layout.frame_target(tau).to(dev)
        miss = (others & ~keep).expand(len(d), -1)
        out.append(pc.log_prob(d, miss) - joint_ctx)
    return torch.stack(out, 1)


class LLRS:
    """Log-likelihood ratio score, calibrated on ground-truth training pairs."""

    def __init__(self, stft: STFT, ty: int):
        self.frame_of_step, w = stft.step_weight(ty)
        self.w = np.asarray(w)

    def fit(self, train_frame_cwll: np.ndarray) -> "LLRS":
        self.max_ = np.max(train_frame_cwll, axis=0)
        self.min_ = np.min(train_frame_cwll, axis=0)
        return self

    def steps(self, frame_cwll: np.ndarray) -> np.ndarray:
        """LLRS(n) for every forecast step: (B, Ty)."""
        tau = np.asarray(self.frame_of_step)
        lam = self.max_[tau] - self.w * frame_cwll[:, tau]
        lam_max = np.maximum(self.max_[tau] - self.min_[tau], 1e-12)
        return np.sqrt(np.abs(lam) / lam_max)


# --------------------------------------------------------- returns to targets
def smoothed_from_path(r_bps: np.ndarray, horizons) -> np.ndarray:
    """FI-2010 targets y^k = mean_{i<=k} m_{t+i} / m_t - 1 from future log-returns in bps."""
    cum = np.cumsum(r_bps * 1e-4, axis=1)
    growth = np.expm1(cum)
    return np.stack([growth[:, :k].mean(1) for k in horizons], 1)
