"""Whittle Einsum Network (WEin): an einsum circuit over STFT coefficients, trained by EM.

The structure follows EiNets (Peharz et al., 2020) as used by the PWN of Yu et al. (2022):

* **Leaves.** Every variable is one complex STFT coefficient d = [Re, Im] in R^2. Each leaf
  is a bivariate Gaussian in exponential-family form with sufficient statistics
  T(d) = (d, d d^T). Its covariance is parameterised by a Cholesky factor
  Sigma = G G^T with lower-triangular G and diag(G) > 0, i.e. n_G = 3 numbers instead of
  D^2 = 4, which keeps Sigma positive definite through every EM update. Bins that are
  always real (DC, Nyquist) have their imaginary part marginalised, so their leaves are
  the univariate marginal N(Re; mu_0, Sigma_00).
* **Region graph.** R random balanced binary trees of depth D over the variables (RAT
  structure). A leaf region holds K factorised leaf components over its variables.
* **Einsum layers.** A partition with child regions L, R of K units each gives K units
  ``out_o = sum_{i,j} W[o, i, j] L_i R_j`` (one einsum per layer, in log space with the
  usual max-shift). The R trees are mixed at the root.

Queries are exact: a missing variable's leaf is replaced by 1 (log 0), which marginalises
it, so the conditional Whittle log-likelihood is two passes,
``log p(y | x) = log p(x, y) - log p(x)``.

**EM.** For a batch, ``log P`` is differentiated with respect to the (normalised) sum
weights and the leaf log-densities. ``W * dlogP/dW`` are the expected sum-weight counts and
``dlogP/d log leaf`` the leaf posteriors, which weight the leaf sufficient statistics.
Parameters move towards the M-step solution with an online step size (stochastic EM).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn

LOG_2PI = math.log(2 * math.pi)


def random_binary_trees(n_vars: int, depth: int, n_reps: int, seed: int = 0) -> np.ndarray:
    """Leaf-region assignment (R, V): each repetition splits a random permutation of the
    variables into 2^depth contiguous, balanced leaf regions."""
    rng = np.random.default_rng(seed)
    n_leaf = 2 ** depth
    if n_vars < n_leaf:
        raise ValueError(f"{n_vars} variables cannot fill {n_leaf} leaf regions")
    out = np.empty((n_reps, n_vars), dtype=np.int64)
    bounds = np.linspace(0, n_vars, n_leaf + 1).round().astype(int)
    for r in range(n_reps):
        perm = rng.permutation(n_vars)
        for leaf in range(n_leaf):
            out[r, perm[bounds[leaf]:bounds[leaf + 1]]] = leaf
    return out


class WEin(nn.Module):
    def __init__(self, n_vars: int, real_vars: np.ndarray | torch.Tensor, *, k: int = 8,
                 depth: int = 3, n_reps: int = 8, min_var: float = 1e-4, max_var: float = 10.0,
                 seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.n_vars, self.k, self.depth, self.n_reps = n_vars, k, depth, n_reps
        self.min_var, self.max_var = min_var, max_var
        assign = torch.as_tensor(random_binary_trees(n_vars, depth, n_reps, seed))
        n_leaf = 2 ** depth
        self.register_buffer("assign", assign)
        self.register_buffer("onehot", torch.nn.functional.one_hot(assign, n_leaf).to(torch.get_default_dtype()))  # (R,V,L)
        self.register_buffer("real_vars", torch.as_tensor(real_vars, dtype=torch.bool))
        # leaf parameters per (repetition, variable, component)
        self.register_buffer("mu", 0.1 * torch.randn(n_reps, n_vars, k, 2, generator=g))
        chol = torch.zeros(n_reps, n_vars, k, 2, 2)
        chol[..., 0, 0] = 1.0
        chol[..., 1, 1] = 1.0
        self.register_buffer("chol", chol)
        # einsum layers: layer d maps 2^(d+1) child regions to 2^d regions; the root has 1 unit
        self.weights = []
        for d in range(depth - 1, -1, -1):
            k_out = 1 if d == 0 else k
            w = torch.rand(n_reps, 2 ** d, k_out, k, k, generator=g) + 0.5
            w = w / w.sum((-1, -2), keepdim=True)
            name = f"w{d}"
            self.register_buffer(name, w)
            self.weights.append(name)
        self.register_buffer("mix", torch.full((n_reps,), 1.0 / n_reps))
        self.history: list[dict] = []

    # ---------------------------------------------------------------- leaves
    def leaf_log_prob(self, d: torch.Tensor, miss: torch.Tensor | None = None) -> torch.Tensor:
        """Leaf log-densities (B, R, V, K) of coefficients d (B, V, 2); missing vars give 0."""
        mu, g = self.mu, self.chol
        diff = d[:, None, :, None, :] - mu  # (B, R, V, K, 2)
        a, c, b = g[..., 0, 0], g[..., 1, 0], g[..., 1, 1]
        z1 = diff[..., 0] / a
        z2 = (diff[..., 1] - c * z1) / b
        full = -0.5 * (z1 * z1 + z2 * z2) - LOG_2PI - torch.log(a) - torch.log(b)
        # marginal of Re alone: N(Re; mu_0, a^2)
        re_only = -0.5 * (z1 * z1 + LOG_2PI) - torch.log(a)
        lp = torch.where(self.real_vars[None, None, :, None], re_only, full)
        if miss is not None:
            lp = lp.masked_fill(miss[:, None, :, None], 0.0)
        return lp

    # --------------------------------------------------------------- forward
    @staticmethod
    def _einsum_layer(left: torch.Tensor, right: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ml = left.max(-1, keepdim=True).values.clamp_min(-1e30)
        mr = right.max(-1, keepdim=True).values.clamp_min(-1e30)
        pl, pr = torch.exp(left - ml), torch.exp(right - mr)
        prod = torch.einsum("brli,brlj,rloij->brlo", pl, pr, w)
        return torch.log(prod.clamp_min(1e-300)) + ml + mr

    def forward_from_leaves(self, leaf_lp: torch.Tensor) -> torch.Tensor:
        """log P per sample from leaf log-densities (B, R, V, K)."""
        h = torch.einsum("brvk,rvl->brlk", leaf_lp, self.onehot)  # leaf regions (B,R,L,K)
        for name in self.weights:
            w = getattr(self, name)
            h = self._einsum_layer(h[:, :, 0::2], h[:, :, 1::2], w)
        root = h[:, :, 0, 0]  # (B, R)
        return torch.logsumexp(root + torch.log(self.mix), -1)

    def log_prob(self, d: torch.Tensor, miss: torch.Tensor | None = None) -> torch.Tensor:
        """Exact log p(d_O) for coefficients d (B, V, 2) with variables ``miss`` (B, V) missing."""
        return self.forward_from_leaves(self.leaf_log_prob(d, miss))

    def cond_log_prob(self, d: torch.Tensor, target: torch.Tensor,
                      miss: torch.Tensor | None = None) -> torch.Tensor:
        """log p(d_target | d_rest) = log p(all observed) - log p(observed without target).

        ``target`` (V,) or (B, V) boolean marks the queried variables.
        """
        b = d.shape[0]
        target = target.expand(b, -1) if target.dim() == 1 else target
        miss = torch.zeros_like(target) if miss is None else miss
        joint = self.log_prob(d, miss)
        marg = self.log_prob(d, miss | target)
        return joint - marg

    # ------------------------------------------------------------------- EM
    def _params_for_grad(self):
        ws = [getattr(self, n).clone().requires_grad_(True) for n in self.weights]
        mix = self.mix.clone().requires_grad_(True)
        return ws, mix

    def _forward_with(self, leaf_lp, ws, mix):
        h = torch.einsum("brvk,rvl->brlk", leaf_lp, self.onehot)
        for w in ws:
            h = self._einsum_layer(h[:, :, 0::2], h[:, :, 1::2], w)
        return torch.logsumexp(h[:, :, 0, 0] + torch.log(mix), -1)

    @torch.no_grad()
    def em_step(self, d: torch.Tensor, step: float) -> float:
        """One stochastic EM update on a complete batch d (B, V, 2). Returns mean log P."""
        with torch.enable_grad():
            leaf_lp = self.leaf_log_prob(d).requires_grad_(True)
            ws, mix = self._params_for_grad()
            ll = self._forward_with(leaf_lp, ws, mix)
            grads = torch.autograd.grad(ll.sum(), [leaf_lp, mix, *ws])
        post, g_mix, g_ws = grads[0], grads[1], grads[2:]
        # sum weights: expected counts, renormalised per output unit
        for name, w, gw in zip(self.weights, ws, g_ws):
            counts = (w * gw).detach()
            target = counts / counts.sum((-1, -2), keepdim=True).clamp_min(1e-30)
            cur = getattr(self, name)
            new = (1 - step) * cur + step * target
            setattr(self, name, new / new.sum((-1, -2), keepdim=True))
        cm = (mix * g_mix).detach()
        self.mix = (1 - step) * self.mix + step * cm / cm.sum().clamp_min(1e-30)
        # leaves: posterior-weighted sufficient statistics
        p = post.detach()  # (B, R, V, K)
        s0 = p.sum(0).clamp_min(1e-8)  # (R, V, K)
        s1 = torch.einsum("brvk,bvi->rvki", p, d)
        s2 = torch.einsum("brvk,bvi,bvj->rvkij", p, d, d)
        mu_hat = s1 / s0[..., None]
        cov_hat = s2 / s0[..., None, None] - mu_hat[..., :, None] * mu_hat[..., None, :]
        mu_cur = self.mu
        cov_cur = self.chol @ self.chol.transpose(-1, -2)
        # online update in expectation-parameter space: (E[d], E[dd^T])
        e1 = (1 - step) * mu_cur + step * mu_hat
        e2 = ((1 - step) * (cov_cur + mu_cur[..., :, None] * mu_cur[..., None, :])
              + step * (cov_hat + mu_hat[..., :, None] * mu_hat[..., None, :]))
        cov = e2 - e1[..., :, None] * e1[..., None, :]
        self.mu, self.chol = e1, self._safe_cholesky(cov)
        self._reset_real_imag()
        return float(ll.mean())

    def _safe_cholesky(self, cov: torch.Tensor) -> torch.Tensor:
        cov = 0.5 * (cov + cov.transpose(-1, -2))
        v0 = cov[..., 0, 0].clamp(self.min_var, self.max_var)
        a = v0.sqrt()
        c = cov[..., 1, 0] / a
        v1 = (cov[..., 1, 1] - c * c)
        b = v1.clamp(self.min_var, self.max_var).sqrt()
        # keep the correlation bounded so that b stays meaningful
        lim = 0.999 * cov[..., 1, 1].clamp_min(self.min_var).sqrt()
        c = torch.maximum(torch.minimum(c, lim), -lim)
        g = torch.zeros_like(cov)
        g[..., 0, 0], g[..., 1, 0], g[..., 1, 1] = a, c, b
        return g

    def _reset_real_imag(self) -> None:
        """Bins that are always real carry no imaginary information: keep those parameters fixed."""
        rv = self.real_vars
        self.mu[:, rv, :, 1] = 0.0
        self.chol[:, rv, :, 1, 0] = 0.0
        self.chol[:, rv, :, 1, 1] = 1.0

    @torch.no_grad()
    def init_from_data(self, d: torch.Tensor, seed: int = 0) -> None:
        """Leaf means at random data points, leaf covariances at the data covariance."""
        gen = torch.Generator().manual_seed(seed)
        idx = torch.randint(0, d.shape[0], (self.n_reps, self.k), generator=gen)
        pts = d[idx.flatten()].view(self.n_reps, self.k, self.n_vars, 2).transpose(1, 2)
        self.mu = pts.to(self.mu) + 0.0
        x = d.double()
        m = x.mean(0)
        cov = torch.einsum("bvi,bvj->vij", x - m, x - m) / max(len(x) - 1, 1)
        self.chol = self._safe_cholesky(cov.to(self.mu)[None, :, None].expand_as(self.chol).clone())
        self._reset_real_imag()

    def fit_em(self, train: torch.Tensor, val: torch.Tensor, *, epochs: int = 20,
               batch_size: int = 512, step: float = 0.05, patience: int = 3,
               log=print, name: str = "wein") -> "WEin":
        """Stochastic EM with early stopping on the validation log-likelihood."""
        best, best_state, bad = -float("inf"), None, 0
        for ep in range(1, epochs + 1):
            perm = torch.randperm(len(train), device=train.device)
            tot, nb = 0.0, 0
            for s in range(0, len(train), batch_size):
                tot += self.em_step(train[perm[s:s + batch_size]], step)
                nb += 1
            vl = self.mean_log_prob(val)
            self.history.append({"epoch": ep, "train_ll": tot / nb, "val_ll": vl})
            log(f"[{name}] EM epoch {ep:02d} train ll {tot / nb:.3f} val ll {vl:.3f}")
            if vl > best + 1e-4:
                best, best_state, bad = vl, copy.deepcopy(self.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            self.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def mean_log_prob(self, d: torch.Tensor, miss: torch.Tensor | None = None,
                      batch_size: int = 4096) -> float:
        out = [self.log_prob(d[s:s + batch_size], None if miss is None else miss[s:s + batch_size])
               for s in range(0, len(d), batch_size)]
        return float(torch.cat(out).mean())

    def circuit_size(self) -> int:
        """Number of edges of the unrolled circuit (sum-weight entries plus leaf components)."""
        edges = sum(getattr(self, n).numel() for n in self.weights) + self.mix.numel()
        return int(edges + self.n_reps * self.n_vars * self.k)
