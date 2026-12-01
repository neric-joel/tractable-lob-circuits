"""Joint MAP completion of missing order-book ticks under burst dropout (stretch goal, §3.3).

**Representation.** Completion works on the raw 10-level book, so a masked entry is exactly
one model variable and no observed variable is derived from a missing one. Within a
window of T snapshots every price is expressed in basis points from an *anchor*, the last
mid-price known at the window's first snapshot (forward-filled from the masked feed, so it
is available at test time), and every volume as log1p(v / training median). Both are then
standardised with training statistics. The ground truth of a masked entry uses the same
anchor, so targets and inputs agree.

**Models.** A template DSPN over these 40 variables per slice (exact marginals under any
mask) and a WEin over the Gaussian-window STFT coefficients of the window's mid-price
returns, r_s = m_s - m_{s-1} with m_s the mid in anchored bps.

**Two-phase inference** (Dong, Amato, Gogate and Ruozzi, AISTATS 2023):

1. *Local step-by-step MAP.* Walk forward through the window. At slice s, take the
   interface node and, in each of its naive-Bayes blocks, the component with the highest
   posterior given the past (already completed) and the observed entries of slice s; fill
   each missing entry with that component's mean (the mode of the selected mixture
   component). The completed slice is then treated as observed for slice s + 1.
2. *Joint refinement.* Starting from phase 1, the missing entries are moved by gradient
   ascent on the full-sequence objective

       J(x_M) = log p_DSPN(x_O, x_M) + lambda * log p_WEin(STFT(r(x)))

   where the second term scores the complex STFT coefficients of the completed mid path,
   as in the PWN. Observed entries stay fixed. lambda is chosen on validation windows.

Baselines: training mean, forward fill, linear interpolation (uses future observations,
as smoothing does), and the DSPN's exact smoothed conditional mean E[x_M | x_O].
"""

from __future__ import annotations

import numpy as np
import torch

from .data import ASK_PRICE_COLS, BID_PRICE_COLS, N_LOB, PRICE_COLS, VOLUME_COLS
from .models.dspn import TemplateDSPN
from .models.wein import WEin
from .stft import STFT, real_bins


# ---------------------------------------------------------------- representation
def last_known_mid(lob: np.ndarray, seg: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Mid-price known at each snapshot (forward-filled within blocks; NaN before the first)."""
    from .data import _ffill_in_blocks

    ask, bid = lob[:, 0].copy(), lob[:, 2].copy()
    if mask is not None:
        ask[mask[:, 0]] = np.nan
        bid[mask[:, 2]] = np.nan
    return _ffill_in_blocks(0.5 * (ask + bid), seg)


class AnchoredBook:
    """Windows of the book in anchored bps / log volumes, standardised on training windows."""

    def __init__(self, window: int):
        self.window = window

    def raw_windows(self, lob: np.ndarray, starts: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        idx = starts[:, None] + np.arange(self.window)[None]
        w = lob[idx].astype(np.float64)  # (B, T, 40)
        a = anchor[:, None, None]
        out = np.empty_like(w)
        out[..., PRICE_COLS] = (w[..., PRICE_COLS] / a - 1.0) * 1e4
        out[..., VOLUME_COLS] = np.log1p(np.clip(w[..., VOLUME_COLS], 0, None) / self.vol_scale_)
        return out

    def fit(self, lob: np.ndarray, seg: np.ndarray, starts: np.ndarray,
            anchor_mask: np.ndarray | None = None) -> "AnchoredBook":
        """``anchor_mask`` simulates a lossy feed for the anchors only (values stay clean), so that
        training windows see anchors as stale as the test windows' anchors."""
        self.vol_scale_ = np.median(lob[:, VOLUME_COLS], axis=0) + 1e-12
        anchor = last_known_mid(lob, seg, anchor_mask)[starts]
        z = self.raw_windows(lob, starts, anchor).reshape(-1, N_LOB)
        self.mean_ = z.mean(0)
        self.std_ = z.std(0) + 1e-8
        return self

    def transform(self, raw: np.ndarray) -> np.ndarray:
        return ((raw - self.mean_) / self.std_).astype(np.float32)

    def to_bps(self, z: np.ndarray | torch.Tensor):
        """Undo the standardisation (prices in anchored bps, volumes in log units)."""
        if isinstance(z, torch.Tensor):
            return z * torch.as_tensor(self.std_, dtype=z.dtype, device=z.device) + torch.as_tensor(
                self.mean_, dtype=z.dtype, device=z.device)
        return z * self.std_ + self.mean_

    def windows(self, lob, seg, starts, mask=None, anchor_mask=None):
        """(clean standardised windows, masked windows with NaN, mask) for window ``starts``.

        The anchor comes from the feed with ``mask`` (or ``anchor_mask`` when given) applied.
        """
        anchor = last_known_mid(lob, seg, mask if anchor_mask is None else anchor_mask)[starts]
        clean = self.transform(self.raw_windows(lob, starts, anchor))
        if mask is None:
            return clean, clean.copy(), np.zeros(clean.shape, dtype=bool)
        m = mask[starts[:, None] + np.arange(self.window)[None]]
        obs = np.where(m, np.nan, clean)
        return clean, obs, m


def valid_starts(seg: np.ndarray, window: int, anchor_ok: np.ndarray, stride: int) -> np.ndarray:
    """Window starts with the window inside one block and a defined anchor."""
    s = np.arange(0, len(seg) - window + 1, stride)
    ok = (seg[s] == seg[s + window - 1]) & anchor_ok[s]
    return s[ok]


# ------------------------------------------------------------------ mid path
def mid_path(z: torch.Tensor, book: AnchoredBook) -> torch.Tensor:
    """Mid-price in anchored bps (B, T) from standardised windows (B, T, 40)."""
    a, b = int(ASK_PRICE_COLS[0]), int(BID_PRICE_COLS[0])
    mu = torch.as_tensor(book.mean_, dtype=z.dtype, device=z.device)
    sd = torch.as_tensor(book.std_, dtype=z.dtype, device=z.device)
    return 0.5 * ((z[..., a] * sd[a] + mu[a]) + (z[..., b] * sd[b] + mu[b]))


class SpectralPrior:
    """WEin over the STFT of a window's mid-price returns (scaled by their training sd)."""

    def __init__(self, book: AnchoredBook, stft: STFT, wein_cfg: dict, seed: int = 0):
        self.book, self.stft = book, stft
        n_ret = book.window - 1
        nf = (n_ret - stft.tw) // stft.stride + 1
        if (n_ret - stft.tw) % stft.stride:
            raise ValueError(f"window {book.window} gives {n_ret} returns, which do not tile into "
                             f"STFT frames of {stft.tw} with stride {stft.stride}")
        self.n_frames = nf
        self.real = real_bins(stft.tw).repeat(nf)
        self.wein = WEin(nf * stft.n_bins, self.real, k=wein_cfg["k"], depth=wein_cfg["depth"],
                         n_reps=wein_cfg["n_reps"], min_var=wein_cfg["min_var"],
                         max_var=wein_cfg["max_var"], seed=seed)
        self.cfg = wein_cfg

    def coeffs(self, z: torch.Tensor) -> torch.Tensor:
        r = torch.diff(mid_path(z, self.book), dim=-1) / self.r_std_
        return self.stft(r).flatten(1, 2)  # (B, V, 2)

    def fit(self, z_train: torch.Tensor, z_val: torch.Tensor, log=print) -> "SpectralPrior":
        dev = z_train.device
        self.wein = self.wein.to(dev)
        r = torch.diff(mid_path(z_train, self.book), dim=-1)
        self.r_std_ = float(r.std()) + 1e-8
        d_tr, d_va = self.coeffs(z_train), self.coeffs(z_val)
        self.wein.init_from_data(d_tr)
        c = self.cfg
        self.wein.fit_em(d_tr, d_va, epochs=c["epochs"], batch_size=c["batch_size"], step=c["step"],
                         patience=c["patience"], log=log, name="wein-mid")
        return self

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        return self.wein.log_prob(self.coeffs(z))


# ------------------------------------------------------------------ baselines
def mean_fill(obs: np.ndarray) -> np.ndarray:
    return np.nan_to_num(obs, nan=0.0)  # standardised training mean


def ffill_window(obs: np.ndarray) -> np.ndarray:
    """Forward fill along time within each window; leading gaps take the training mean."""
    b, t, f = obs.shape
    out = obs.copy()
    for s in range(1, t):
        gap = np.isnan(out[:, s])
        out[:, s][gap] = out[:, s - 1][gap]
    return np.nan_to_num(out, nan=0.0)


def linear_interp(obs: np.ndarray) -> np.ndarray:
    """Linear interpolation along time; ends take the nearest observation, empty series 0."""
    b, t, f = obs.shape
    out = np.zeros_like(obs)
    grid = np.arange(t)
    flat = obs.transpose(0, 2, 1).reshape(-1, t)
    res = np.zeros_like(flat)
    for i, row in enumerate(flat):
        ok = ~np.isnan(row)
        if ok.any():
            res[i] = np.interp(grid, grid[ok], row[ok])
    out[:] = res.reshape(b, f, t).transpose(0, 2, 1)
    return out


# ---------------------------------------------------------------- two-phase MAP
@torch.no_grad()
def local_map(model: TemplateDSPN, x: torch.Tensor) -> torch.Tensor:
    """Phase 1: step-by-step MAP completion of windows x (B, T, F) with NaN = missing."""
    b, t, f = x.shape
    miss = torch.isnan(x)
    out = torch.nan_to_num(x).clone()
    lm = model.log_mix().transpose(1, 2)  # (K, C, Fb)
    log_a = model.log_trans()
    post = None
    for s in range(t):
        xs, ms = out[:, s], miss[:, s]
        blk = model.block_log_probs(xs, ms) + lm  # (B, K, C, Fb)
        e = torch.logsumexp(blk, 2).sum(-1)  # (B, K) log e_j(x_s,O)
        prior = model.log_init() if post is None else torch.logsumexp(post[:, :, None] + log_a, 1)
        j = (prior + e).argmax(-1)  # (B,)
        comp = blk[torch.arange(b), j].argmax(1)  # (B, Fb): best component per block of node j
        assign = model.assign[j]  # (B, F) block of each feature in node j
        c_f = torch.gather(comp, 1, assign)  # (B, F)
        mu = model.mu[j]  # (B, C, F)
        fill = torch.gather(mu, 1, c_f[:, None, :]).squeeze(1)
        out[:, s] = torch.where(ms, fill, xs)
        # the completed slice is treated as observed when moving on
        e_full = model.emission(out[:, s], torch.zeros_like(ms))
        joint = prior + e_full
        post = joint - torch.logsumexp(joint, -1, keepdim=True)
    return out


def joint_refine(model: TemplateDSPN, x: torch.Tensor, init: torch.Tensor,
                 prior: SpectralPrior | None = None, lam: float = 0.0, steps: int = 150,
                 lr: float = 0.05) -> torch.Tensor:
    """Phase 2: gradient ascent of log p_DSPN + lam * log p_WEin over the missing entries.

    The objective is separable over windows, so each window keeps its best iterate (the start
    included): the result never scores below the phase-1 completion.
    """
    miss = torch.isnan(x)
    base = torch.nan_to_num(x)
    free = init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([free], lr=lr)
    none = torch.zeros_like(miss)

    def objective(z):
        obj = model.log_prob(z, none)
        if prior is not None and lam > 0:
            obj = obj + lam * prior.log_prob(z)
        return obj

    for p in model.parameters():
        p.requires_grad_(False)
    best_z = torch.where(miss, init, base).detach()
    with torch.no_grad():
        best_obj = objective(best_z)
    for _ in range(steps):
        z = torch.where(miss, free, base)
        obj = objective(z)
        with torch.no_grad():
            better = obj.detach() > best_obj
            best_obj = torch.where(better, obj.detach(), best_obj)
            best_z = torch.where(better[:, None, None], z.detach(), best_z)
        opt.zero_grad(set_to_none=True)
        (-obj.sum()).backward()
        opt.step()
    with torch.no_grad():  # score the final iterate too
        z = torch.where(miss, free, base)
        obj = objective(z)
        better = obj > best_obj
        best_z = torch.where(better[:, None, None], z, best_z)
    for p in model.parameters():
        p.requires_grad_(True)
    return best_z


def complete_batched(fn, x: torch.Tensor, batch_size: int, **kw) -> torch.Tensor:
    return torch.cat([fn(x[s:s + batch_size], **{k: (v[s:s + batch_size] if isinstance(v, torch.Tensor)
                                                      and v.shape[:1] == x.shape[:1] else v)
                                                  for k, v in kw.items()})
                      for s in range(0, len(x), batch_size)])


# --------------------------------------------------------------------- scoring
def completion_errors(pred: np.ndarray, clean: np.ndarray, mask: np.ndarray, book: AnchoredBook) -> dict:
    """Errors on masked entries in natural units: prices and mid in bps, volumes in log units."""
    p, c = book.to_bps(pred), book.to_bps(clean)
    out = {}
    for name, cols in (("price", PRICE_COLS), ("volume", VOLUME_COLS)):
        m = mask[..., cols]
        err = (p[..., cols] - c[..., cols])[m]
        out[f"{name}_rmse"] = float(np.sqrt(np.mean(err ** 2))) if err.size else float("nan")
        out[f"{name}_mae"] = float(np.mean(np.abs(err))) if err.size else float("nan")
        out[f"{name}_n"] = int(m.sum())
    a, b = int(ASK_PRICE_COLS[0]), int(BID_PRICE_COLS[0])
    mid_p = 0.5 * (p[..., a] + p[..., b])
    mid_c = 0.5 * (c[..., a] + c[..., b])
    mm = mask[..., a] | mask[..., b]
    err = (mid_p - mid_c)[mm]
    out["mid_rmse"] = float(np.sqrt(np.mean(err ** 2))) if err.size else float("nan")
    out["mid_mae"] = float(np.mean(np.abs(err))) if err.size else float("nan")
    return out
