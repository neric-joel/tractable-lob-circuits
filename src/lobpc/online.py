"""Online adaptation of the template DSPN to intraday regime shifts (stretch goal, §3.3).

Three learners start from the same DSPN trained offline on days 1-7 and see the test
stream (days 8-10) once, in time order, in chunks of non-overlapping windows. Every chunk
is scored before the learner updates on it (prequential evaluation), so all reported
log-likelihoods are out of sample.

* **Online EM** (parameters only). The expected sufficient statistics of the DSPN are those
  of a hidden-state model whose emissions are the slice networks: smoothed interface
  posteriors gamma_s(j), pairwise posteriors xi_s(i, j) for the template's interior sum
  nodes, and, inside product node j, the posterior of each naive-Bayes component given the
  block's observed variables. Missing variables keep their leaves at 1, so the E-step is
  exact under any mask, and they add nothing to the Gaussian statistics. Following Cappé
  and Moulines (2009), running averages S <- (1 - eta) S + eta S_chunk are kept per window
  and the M-step is solved in closed form after every chunk. A constant eta forgets
  geometrically, which is what lets the model track a drifting stream.
* **Online structure learning** (Strudel-style). Strudel (Dang, Vergari and Van den Broeck,
  2020) grows a circuit greedily with local, flow-guided edits. Here the edits act on the
  template, so every unrolled circuit stays smooth, decomposable and invariant:
  *split* the interface node carrying the most circuit flow into two (K -> K + 1),
  *prune* a node whose flow has fallen below a threshold (K -> K - 1), and *re-partition*
  the product node of the busiest interface node with GetPartition (Algorithms 2-3 of
  Melibari et al., the medium milestone's local search). A proposal is fitted on a buffer
  of recent chunks and accepted only if it beats the incumbent, refitted for the same
  number of steps and against the incumbent as it is, on the most recent chunks (held out of
  that fit), by at least ``margin_se`` paired standard errors. Refits are shrunk towards the
  long-run running statistics so they do not overfit the buffer. Edits are tried every
  ``edit_every`` chunks and whenever a Page-Hinkley test on the chunk log-likelihood
  raises a drift alarm. Nothing is ever retrained from scratch.
* **Windowed refit** (reference). Every ``refit_every`` chunks the offline model is refitted
  by batch EM on the buffer of recent chunks: the "full retraining" that online learning is
  meant to avoid, at a comparable data budget.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from .models.dspn import (TemplateDSPN, apply_partition, check_template_invariance, check_unrolled,
                          get_partition, template_graph)


# --------------------------------------------------------------------- E-step
@dataclass
class Stats:
    """Expected sufficient statistics of a TemplateDSPN, averaged per window."""

    init: torch.Tensor   # (K,)       E[1{z_1 = j}]
    trans: torch.Tensor  # (K, K)     E[#{z_{s-1} = i, z_s = j}]
    mix: torch.Tensor    # (K, F, C)  E[#{node j, block b uses component c}]
    s0: torch.Tensor     # (K, C, F)  posterior mass on observed entries
    s1: torch.Tensor     # (K, C, F)  ... times x
    s2: torch.Tensor     # (K, C, F)  ... times x^2

    def blend(self, other: "Stats", eta: float) -> "Stats":
        return Stats(*[(1 - eta) * a + eta * b for a, b in zip(self.astuple(), other.astuple())])

    def astuple(self):
        return (self.init, self.trans, self.mix, self.s0, self.s1, self.s2)

    def scaled(self, c: float) -> "Stats":
        return Stats(*[c * a for a in self.astuple()])

    def __add__(self, other: "Stats") -> "Stats":
        return Stats(*[a + b for a, b in zip(self.astuple(), other.astuple())])


@torch.no_grad()
def e_step(model: TemplateDSPN, x: torch.Tensor, batch_size: int = 256) -> tuple[Stats, torch.Tensor]:
    """Exact expected statistics over windows x (B, T, F) with NaN = missing.

    Returns the statistics averaged over the B windows and log p(x_O) per window (B,).
    """
    k, c, f = model.n_states, model.n_comp, model.n_features
    dev = model.mu.device
    tot = None
    logps = []
    log_a = model.log_trans()
    lm = model.log_mix().transpose(1, 2)  # (K, C, Fb)
    for s in range(0, len(x), batch_size):
        xb = x[s:s + batch_size].to(dev)
        miss = torch.isnan(xb)
        b, t, _ = xb.shape
        alphas, e = model.forward_messages(xb, miss)
        beta = torch.zeros_like(alphas[:, -1])
        betas = [beta]
        for q in range(t - 1, 0, -1):
            beta = torch.logsumexp(log_a[None] + (e[:, q] + beta)[:, None, :], dim=-1)
            betas.insert(0, beta)
        betas = torch.stack(betas, 1)
        logp = torch.logsumexp(alphas[:, -1], -1)
        logps.append(logp)
        gamma = (alphas + betas - logp[:, None, None]).exp()  # (B, T, K)
        if t > 1:
            lxi = (alphas[:, :-1, :, None] + log_a[None, None]
                   + (e[:, 1:] + betas[:, 1:])[:, :, None, :] - logp[:, None, None, None])
            trans = lxi.exp().sum((0, 1))
        else:
            trans = torch.zeros(k, k, device=dev)
        xf, mf = xb.reshape(b * t, f), miss.reshape(b * t, f)
        g = gamma.reshape(b * t, k)
        blk = model.block_log_probs(xf, mf)  # (N, K, C, Fb)
        r = torch.softmax(blk + lm, dim=2)  # P(component | node, block's observed variables)
        mix = torch.einsum("nk,nkcb->kbc", g, r)
        rf = torch.gather(r, -1, model.assign[None, :, None, :].expand_as(r))  # (N, K, C, F)
        obs = (~mf).to(xf.dtype)
        xv = torch.nan_to_num(xf)
        w = g[:, :, None, None] * rf * obs[:, None, None, :]
        st = Stats(gamma[:, 0].sum(0), trans, mix, w.sum(0),
                   torch.einsum("nkcf,nf->kcf", w, xv), torch.einsum("nkcf,nf->kcf", w, xv * xv))
        tot = st if tot is None else tot + st
    return tot.scaled(1.0 / len(x)), torch.cat(logps)


def _logit_bounded(sd: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    p = ((sd - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)
    return torch.log(p) - torch.log1p(-p)


@torch.no_grad()
def m_step(model: TemplateDSPN, st: Stats, prior: float = 1e-2, min_mass: float = 1e-4) -> None:
    """Closed-form M-step in place. The Dirichlet pseudo-count ``prior`` is relative to each
    row's mass, so it means the same whether the statistics come from one chunk or many."""
    k = model.n_states

    def norm_log(counts: torch.Tensor) -> torch.Tensor:
        mass = counts.sum(-1, keepdim=True)
        p = counts + prior * mass.clamp_min(1e-8) / counts.shape[-1] + 1e-12
        return torch.log(p / p.sum(-1, keepdim=True))

    model.init_logits.copy_(norm_log(st.init))
    model.trans_logits.copy_(norm_log(st.trans))
    model.mix_logits.copy_(norm_log(st.mix))
    ok = st.s0 > min_mass
    mu = torch.where(ok, st.s1 / st.s0.clamp_min(1e-12), model.mu)
    var = st.s2 / st.s0.clamp_min(1e-12) - mu * mu
    lo, hi = model.std_min, model.std_max
    sd = var.clamp_min(0).sqrt().clamp(lo * 1.001, hi * 0.999)
    sd = torch.where(ok, sd, model.sd())
    model.mu.copy_(mu)
    model.raw_sd.copy_(_logit_bounded(sd, lo, hi))
    del k


# ------------------------------------------------------------- online EM learner
class OnlineEM:
    """Stochastic EM with a constant step size eta (exponential forgetting)."""

    def __init__(self, model: TemplateDSPN, init_stats, eta: float = 0.05, prior: float = 1e-2):
        """``init_stats``: running statistics to start from (a :class:`Stats`, or windows to compute
        them on). They should summarise the offline training data, so that the first M-step stays
        close to the offline model instead of refitting it to a small sample."""
        self.model = copy.deepcopy(model).eval()
        self.eta, self.prior = eta, prior
        self.stats = init_stats if isinstance(init_stats, Stats) else e_step(self.model, init_stats)[0]

    def update(self, windows: torch.Tensor) -> None:
        st, _ = e_step(self.model, windows)
        self.stats = self.stats.blend(st, self.eta)
        m_step(self.model, self.stats, self.prior)


@torch.no_grad()
def batch_em(model: TemplateDSPN, windows: torch.Tensor, iters: int = 10, prior: float = 1e-2,
             anchor: Stats | None = None, anchor_weight: float = 0.0) -> TemplateDSPN:
    """Plain EM on a fixed set of windows (optionally shrunk towards ``anchor`` statistics)."""
    for _ in range(iters):
        st, _ = e_step(model, windows)
        if anchor is not None and anchor_weight > 0:
            st = st.blend(anchor, anchor_weight)
        m_step(model, st, prior)
    return model


# ------------------------------------------------------------- structure edits
@torch.no_grad()
def resize_states(model: TemplateDSPN, keep: list[int], clone: int | None = None,
                  mu_shift: torch.Tensor | None = None) -> TemplateDSPN:
    """New DSPN over interface nodes ``keep`` (in that order), plus a copy of node ``clone``.

    A cloned node takes half of the incoming transition mass of its parent (both copies keep
    the parent's outgoing row), and the two copies' means move to mu +/- ``mu_shift`` (F,),
    which breaks their symmetry. With no clone the transition rows are renormalised over the
    kept nodes. Every interface node still has the same scope, so the template's invariance
    conditions are unaffected.
    """
    k_new = len(keep) + (clone is not None)
    new = TemplateDSPN(model.n_features, k_new, model.n_comp, n_horizons=model.n_horizons,
                       n_classes=model.n_classes, std_min=model.std_min, std_max=model.std_max)
    new = new.to(model.mu.device)
    idx = list(keep) + ([clone] if clone is not None else [])
    it = torch.as_tensor(idx, device=model.mu.device)
    init = model.log_init().exp()[it]
    trans = model.log_trans().exp()[it][:, it]
    if clone is not None:
        init[[idx.index(clone), -1]] = init[-1] / 2
        trans[:, [idx.index(clone), -1]] = trans[:, [-1]] / 2
    new.init_logits.copy_(torch.log(init / init.sum() + 1e-12))
    new.trans_logits.copy_(torch.log(trans / trans.sum(-1, keepdim=True) + 1e-12))
    new.mix_logits.copy_(model.mix_logits[it])
    new.mu.copy_(model.mu[it])
    new.raw_sd.copy_(model.raw_sd[it])
    new.assign.copy_(model.assign[it])
    if model.n_horizons:
        new.class_logits.copy_(model.class_logits[it])
    if clone is not None and mu_shift is not None:
        new.mu[idx.index(clone)] += mu_shift
        new.mu[-1] -= mu_shift
    return new


@torch.no_grad()
def convert_stats(st: Stats, keep: list[int], clone: int | None = None) -> Stats:
    """Running statistics re-indexed like :func:`resize_states`: a clone and its parent each
    take half of the parent's mass (rows and columns of the transition counts are halved)."""
    idx = list(keep) + ([clone] if clone is not None else [])
    it = torch.as_tensor(idx, device=st.init.device)
    out = Stats(st.init[it].clone(), st.trans[it][:, it].clone(), st.mix[it].clone(), st.s0[it].clone(),
                st.s1[it].clone(), st.s2[it].clone())
    if clone is not None:
        both = [idx.index(clone), len(idx) - 1]
        out.init[both] /= 2
        out.trans[both, :] /= 2
        out.trans[:, both] /= 2
        for a in (out.mix, out.s0, out.s1, out.s2):
            a[both] /= 2
    return out


@torch.no_grad()
def anchored_refit(model: TemplateDSPN, windows: torch.Tensor, anchor: Stats, iters: int, prior: float,
                   rho: float = 0.5, fresh_mix: tuple = ()) -> Stats:
    """EM on recent windows, shrunk towards long-run statistics: S = (1 - rho) anchor + rho E[S | windows].

    The anchor keeps the refit from overfitting a short buffer. Nodes in ``fresh_mix`` have a new
    block partition, so their mixture counts are taken from the recent windows alone.
    Returns the statistics of the last iteration (the model is updated in place).
    """
    st = anchor
    for _ in range(iters):
        e, _ = e_step(model, windows)
        a = anchor
        if fresh_mix:
            mix = a.mix.clone()
            for j in fresh_mix:
                mix[j] = e.mix[j] * a.mix[j].sum() / e.mix[j].sum().clamp_min(1e-12)
            a = Stats(a.init, a.trans, mix, a.s0, a.s1, a.s2)
        st = a.blend(e, rho)
        m_step(model, st, prior)
    return st


def node_flow(stats: Stats) -> torch.Tensor:
    """Share of the circuit flow through each interface node (sums to 1)."""
    occ = stats.trans.sum(0) + stats.init
    return occ / occ.sum().clamp_min(1e-12)


@torch.no_grad()
def split_direction(model: TemplateDSPN, windows: torch.Tensor, j: int, scale: float = 0.5) -> torch.Tensor:
    """Mean shift for splitting node j: the leading principal direction of the residuals of
    the snapshots it explains (weighted by gamma), scaled by ``scale`` standard deviations."""
    x = windows.to(model.mu.device)
    gamma = model.smooth(x, torch.isnan(x)).exp()[..., j].reshape(-1)
    xf = x.reshape(-1, x.shape[-1])
    centre = model.mu[j].mean(0)
    res = torch.where(torch.isnan(xf), torch.zeros_like(xf), xf - centre)
    w = gamma / gamma.sum().clamp_min(1e-12)
    cov = (res * w[:, None]).T @ res
    vals, vecs = torch.linalg.eigh(cov)
    return scale * vals[-1].clamp_min(0).sqrt() * vecs[:, -1]


def _valid_template(model: TemplateDSPN) -> bool:
    return all(check_template_invariance(*template_graph(model)).values()) and check_unrolled(model, 3)


class PageHinkley:
    """Page-Hinkley test for a drop in the mean of a stream (the chunk log-likelihood).

    m_n = sum_{i<=n} (mean_i - v_i - delta); an alarm is raised when m_n exceeds its running
    minimum by ``threshold``, after which the test restarts.
    """

    def __init__(self, delta: float = 0.005, threshold: float = 0.5, burn_in: int = 5):
        self.delta, self.threshold, self.burn_in = delta, threshold, burn_in
        self.reset()

    def reset(self) -> None:
        self.n, self.mean, self.cum, self.min_cum = 0, 0.0, 0.0, 0.0

    def update(self, value: float) -> bool:
        self.n += 1
        self.mean += (value - self.mean) / self.n
        self.cum += self.mean - value - self.delta
        self.min_cum = min(self.min_cum, self.cum)
        alarm = self.n > self.burn_in and self.cum - self.min_cum > self.threshold
        if alarm:
            self.reset()
        return alarm


class OnlineStructure(OnlineEM):
    """Online EM plus flow-guided structure edits on the template (see module docstring)."""

    def __init__(self, model: TemplateDSPN, init_stats, *, eta: float = 0.05,
                 prior: float = 1e-2, k_min: int = 4, k_max: int = 64, edit_every: int = 10,
                 buffer_chunks: int = 8, holdout_chunks: int = 2, refine_iters: int = 3, rho: float = 0.5,
                 margin_se: float = 2.0, prune_flow: float = 0.002, corr: np.ndarray | None = None,
                 ph: dict | None = None, seed: int = 0):
        super().__init__(model, init_stats, eta, prior)
        self.k_min, self.k_max = k_min, k_max
        self.edit_every, self.buffer_chunks, self.refine_iters = edit_every, buffer_chunks, refine_iters
        self.holdout_chunks, self.rho, self.margin_se = holdout_chunks, rho, margin_se
        self.prune_flow = prune_flow
        self.corr = corr
        self.rng = np.random.default_rng(seed)
        self.buffer: list[torch.Tensor] = []
        self.n_chunks = 0
        self.ph = PageHinkley(**(ph or {}))
        self.log: list[dict] = []

    def observe_score(self, ll_per_tick: float) -> bool:
        return self.ph.update(ll_per_tick)

    def update(self, windows: torch.Tensor, alarm: bool = False) -> None:
        """Edit round (if due) on the model as it was before this chunk, then online EM on it.

        The most recent ``holdout_chunks`` chunks (including this one, which the caller has
        just scored) are held out of every structure fit and decide acceptance.
        """
        self.buffer = (self.buffer + [windows.cpu()])[-self.buffer_chunks:]
        self.n_chunks += 1
        due = alarm or self.n_chunks % self.edit_every == 0
        if due and len(self.buffer) >= self.holdout_chunks + 2:
            self._edit_round("drift" if alarm else "periodic")
        super().update(windows)

    # ------------------------------------------------------------ edit round
    def _proposals(self, fit_x: torch.Tensor):
        """(name, candidate model, anchor statistics, nodes with a new partition)."""
        m, k = self.model, self.model.n_states
        flow = node_flow(self.stats).cpu().numpy()
        out = []
        if k < self.k_max:
            j = int(flow.argmax())
            shift = split_direction(m, fit_x, j)
            out.append((f"split node {j} (flow {flow[j]:.3f})",
                        resize_states(m, list(range(k)), clone=j, mu_shift=shift),
                        convert_stats(self.stats, list(range(k)), clone=j), ()))
        low = np.flatnonzero(flow < self.prune_flow)
        if k > self.k_min and len(low):
            j = int(low[flow[low].argmin()])
            keep = [q for q in range(k) if q != j]
            out.append((f"prune node {j} (flow {flow[j]:.4f})", resize_states(m, keep),
                        convert_stats(self.stats, keep), ()))
        if self.corr is not None:
            j = int(flow.argmax())
            cand = copy.deepcopy(m)
            proposal = get_partition(cand.blocks(j), self.corr, self.rng)
            apply_partition(cand, j, proposal, self.rng)
            out.append((f"re-partition node {j} -> {len(proposal)} blocks", cand, self.stats, (j,)))
        return out

    def _edit_round(self, reason: str) -> None:
        t0 = time.time()
        dev = self.model.mu.device
        h = self.holdout_chunks
        fit_x = torch.cat(self.buffer[:-h]).to(dev)
        hold_x = torch.cat(self.buffer[-h:]).to(dev)
        inc_lp = e_step(self.model, hold_x)[1]
        # control: the incumbent refitted exactly like each candidate, so that an edit is accepted
        # for its structure and not for the extra EM steps it received
        ctrl = copy.deepcopy(self.model)
        anchored_refit(ctrl, fit_x, self.stats, self.refine_iters, self.prior, self.rho)
        ctrl_lp = e_step(ctrl, hold_x)[1]
        ref = ctrl_lp if float(ctrl_lp.mean()) >= float(inc_lp.mean()) else inc_lp
        best = None
        tried = []
        for name, cand, anchor, fresh in self._proposals(fit_x):
            if not _valid_template(cand):
                tried.append({"edit": name, "valid": False})
                continue
            st = anchored_refit(cand, fit_x, anchor, self.refine_iters, self.prior, self.rho, fresh)
            lp = e_step(cand, hold_x)[1]
            # paired per-window comparison against the better of the control and the incumbent
            d = (lp - ref).double()
            se = float(d.std(unbiased=True) / math.sqrt(len(d))) if len(d) > 1 else float("inf")
            gain = float(d.mean())
            ok = gain > self.margin_se * se
            tried.append({"edit": name, "valid": True, "holdout_ll": float(lp.mean()), "gain": gain,
                          "se": se, "passes": bool(ok)})
            if ok and (best is None or gain > best[0]):
                best = (gain, name, cand, st)
        if best is not None:  # adopt the edit together with its (anchored) statistics
            self.model, self.stats = best[2].eval(), best[3]
        self.log.append({"chunk": self.n_chunks, "reason": reason,
                         "accepted": best[1] if best is not None else "keep", "k": self.model.n_states,
                         "incumbent_ll": float(inc_lp.mean()), "control_ll": float(ctrl_lp.mean()),
                         "tried": tried, "seconds": time.time() - t0})


class WindowedRefit:
    """Reference learner: refit the offline model by batch EM on recent chunks every few chunks."""

    def __init__(self, model: TemplateDSPN, refit_every: int = 10, buffer_chunks: int = 8,
                 iters: int = 10, prior: float = 1e-2):
        self.base = copy.deepcopy(model).eval()
        self.model = copy.deepcopy(model).eval()
        self.refit_every, self.buffer_chunks, self.iters, self.prior = refit_every, buffer_chunks, iters, prior
        self.buffer: list[torch.Tensor] = []
        self.n_chunks = 0
        self.seconds: list[float] = []

    def update(self, windows: torch.Tensor) -> None:
        self.buffer = (self.buffer + [windows.cpu()])[-self.buffer_chunks:]
        self.n_chunks += 1
        if self.n_chunks % self.refit_every == 0:
            t0 = time.time()
            data = torch.cat(self.buffer).to(self.base.mu.device)
            self.model = batch_em(copy.deepcopy(self.base), data, self.iters, self.prior)
            self.seconds.append(time.time() - t0)


# ----------------------------------------------------------- stream helpers
def tile_windows(seg: np.ndarray, window: int) -> np.ndarray:
    """Start indices of non-overlapping windows that never cross a block, in time order."""
    starts = []
    bounds = np.r_[0, np.flatnonzero(np.diff(seg)) + 1, len(seg)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        starts.extend(range(a, b - window + 1, window))
    return np.asarray(starts, dtype=np.int64)


def chunk_conditions(lob: np.ndarray, seg: np.ndarray, starts: np.ndarray, window: int,
                     chunk: int, ref: dict | None = None, after_switch: int = 3) -> tuple[list[dict], dict]:
    """Market conditions of each chunk of ``chunk`` windows.

    Realised volatility (sd of mid log-returns in bps), mean relative spread (bps) and mean
    depth (total volume of the 10 levels). ``ref`` holds the thresholds; when None they are
    computed from these chunks (pass the training stream's to classify test chunks).
    """
    mid = 0.5 * (lob[:, 0] + lob[:, 2])
    rows = []
    n_chunks = len(starts) // chunk
    for q in range(n_chunks):
        st = starts[q * chunk:(q + 1) * chunk]
        idx = (st[:, None] + np.arange(window)[None]).ravel()
        r = np.diff(np.log(mid[idx]).reshape(len(st), window), axis=1) * 1e4
        spread = (lob[idx, 0] - lob[idx, 2]) / mid[idx] * 1e4
        depth = lob[idx][:, 1::2].sum(1)
        rows.append({"chunk": q, "start": int(st[0]), "vol": float(r.std()), "spread": float(spread.mean()),
                     "depth": float(depth.mean()), "segments": int(len(np.unique(seg[idx])))})
    if ref is None:
        ref = {"vol_hi": float(np.quantile([r["vol"] for r in rows], 0.9)),
               "spread_hi": float(np.quantile([r["spread"] for r in rows], 0.9)),
               "depth_lo": float(np.quantile([r["depth"] for r in rows], 0.1))}
    last_switch = -10 ** 9
    for q, r in enumerate(rows):
        if q > 0 and (r["segments"] > 1 or seg[rows[q]["start"]] != seg[rows[q - 1]["start"]]):
            last_switch = q
        if q - last_switch <= after_switch:
            cond = "after stock switch"
        elif r["vol"] > ref["vol_hi"]:
            cond = "volatility spike"
        elif r["spread"] > ref["spread_hi"] or r["depth"] < ref["depth_lo"]:
            cond = "low liquidity"
        else:
            cond = "normal"
        r["condition"] = cond
    return rows, ref


def mean_se(v, block: int = 5) -> tuple[float, float]:
    """Mean and batch-means standard error: the series is cut into consecutive blocks of
    ``block`` chunks and the se is that of the block means, which allows for the serial
    correlation of chunk-level gains (online state and market conditions persist)."""
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    nb = len(v) // block
    if nb < 2:
        return float(v.mean()), float("nan")
    means = v[: nb * block].reshape(nb, block).mean(1)
    return float(v.mean()), float(means.std(ddof=1) / math.sqrt(nb))
