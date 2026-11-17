"""Batch-size-1 latency of the DSPN's per-tick update.

Each incoming snapshot costs one template-slice pass: the K product nodes' slice networks
(O(K C F) leaf evaluations, gathered into naive-Bayes blocks), the K interior sum nodes
(O(K^2)) and the class leaves at the top node (O(K H C)). The output-interface values of
the previous slice are cached, so nothing else is re-evaluated (Step 7 of the guide).

Three implementations are timed with ``time.perf_counter_ns`` over a stream of ticks after
a warm-up: PyTorch eager, ``torch.compile`` (when it works on the host) and a NumPy
version with pre-extracted parameters.
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
from scipy.special import logsumexp

from .models.dspn import TemplateDSPN


class NumpyDSPNStep:
    """Exact NumPy port of :meth:`TemplateDSPN.step` plus the class posterior."""

    def __init__(self, model: TemplateDSPN):
        with torch.no_grad():
            m = copy.deepcopy(model).double().cpu()
            self.log_init = m.log_init().numpy().copy()
            self.trans = m.log_trans().exp().numpy().copy()
            self.mu = m.mu.numpy().copy()  # (K, C, F)
            sd = m.sd().numpy()
            self.inv_sd = 1.0 / sd
            self.log_norm = -np.log(sd) - 0.5 * math.log(2 * math.pi)
            self.log_mix = m.log_mix().numpy().transpose(0, 2, 1).copy()  # (K, C, Fb)
            self.assign = m.assign.numpy().copy()
            k, f = self.assign.shape
            self.onehot = np.zeros((k, f, f))
            self.onehot[np.arange(k)[:, None], np.arange(f)[None], self.assign] = 1.0
            self.class_p = (torch.softmax(m.class_logits, -1).numpy().copy()
                            if m.n_horizons else None)
        self.post = None

    def reset(self) -> None:
        self.post = None

    def update(self, x: np.ndarray, miss: np.ndarray) -> np.ndarray:
        z = (np.nan_to_num(x) - self.mu) * self.inv_sd
        lp = self.log_norm - 0.5 * z * z
        lp[:, :, miss] = 0.0
        blk = np.matmul(lp, self.onehot)  # (K, C, F) @ (K, F, Fb)
        e = logsumexp(blk + self.log_mix, axis=1).sum(-1)
        prior = self.log_init if self.post is None else np.log(self.post @ self.trans + 1e-300)
        joint = prior + e
        self.post = np.exp(joint - logsumexp(joint))
        if self.class_p is None:
            return self.post
        return np.einsum("k,khc->hc", self.post, self.class_p)


def _percentiles(ns: np.ndarray) -> dict:
    us = ns / 1e3
    return {"p50_us": float(np.percentile(us, 50)), "p95_us": float(np.percentile(us, 95)),
            "p99_us": float(np.percentile(us, 99)), "mean_us": float(us.mean()), "n_ticks": int(len(us))}


def benchmark(model: TemplateDSPN, x: np.ndarray, miss: np.ndarray, *, warmup: int = 500,
              try_compile: bool = True, log=print) -> dict:
    """Time per-tick updates on a single CPU stream of ticks x (N, F) with mask ``miss``."""
    torch.set_num_threads(1)
    model = copy.deepcopy(model).float().cpu().eval()
    xt = torch.as_tensor(np.nan_to_num(x), dtype=torch.float32)
    mt = torch.as_tensor(miss)
    out = {}

    def run_torch(step_fn, name):
        post = None
        lc = torch.nn.functional.log_softmax(model.class_logits, -1) if model.n_horizons else None
        times = []
        with torch.no_grad():
            for i in range(len(xt)):
                t0 = time.perf_counter_ns()
                post, _ = step_fn(post, xt[i:i + 1], mt[i:i + 1])
                if lc is not None:
                    torch.logsumexp(post[:, :, None, None] + lc[None], dim=1)
                times.append(time.perf_counter_ns() - t0)
        return np.asarray(times[warmup:])

    out["torch_eager"] = _percentiles(run_torch(model.step, "eager"))
    log(f"[latency] torch eager: {out['torch_eager']}")
    if try_compile:
        try:
            compiled = torch.compile(model.step, dynamic=False)
            out["torch_compile"] = _percentiles(run_torch(compiled, "compile"))
            log(f"[latency] torch.compile: {out['torch_compile']}")
        except Exception as exc:  # compilation needs a C++ toolchain on the host
            out["torch_compile"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            log(f"[latency] torch.compile unavailable: {out['torch_compile']['error']}")
    npm = NumpyDSPNStep(model)
    times = []
    for i in range(len(x)):
        t0 = time.perf_counter_ns()
        npm.update(x[i], miss[i])
        times.append(time.perf_counter_ns() - t0)
    out["numpy"] = _percentiles(np.asarray(times[warmup:]))
    log(f"[latency] numpy: {out['numpy']}")
    k, c, f = model.n_states, model.n_comp, model.n_features
    n_blocks = sum(len(model.blocks(j)) for j in range(k))
    out["template_flops"] = int(6 * k * c * f + 3 * c * n_blocks + 2 * k * k
                                + 2 * k * model.n_horizons * model.n_classes)
    out["template_edges"] = model.circuit_size(1) - k * (1 + model.n_horizons * model.n_classes)
    return out
