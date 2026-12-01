"""GPU execution engine and scaling benchmark for deep order books (stretch goal, §3.3).

FI-2010 has 10 levels. To test the 50-level case, :func:`deepen_book` extends a real
10-level book to L levels: each extra level continues the last observed price gap (with
multiplicative noise) and draws its volumes from the level-10 volumes of other snapshots.
The values only need to be realistic in scale; throughput does not depend on them.

Three workloads are timed on the GPU, each in float32 with a float64 reference to bound
the numerical error:

* **DSPN windows**: exact log p(x_O) of windows (B, T, 4L + 1) under 30% random dropout.
* **WEin spectra**: Gaussian-window STFT of every feature channel of a window, then the
  WEin's exact log-likelihood over all channel x frame x bin coefficients.
* **DSPN streaming**: one template-slice update per tick for many independent streams at
  once (the per-tick filter of the medium milestone, batched across instruments).

Each workload runs in three execution modes: PyTorch eager; a captured **CUDA graph**,
which records the whole kernel sequence once and replays it with one launch (it needs no
compiler, so it works where ``torch.compile`` does not); and ``torch.compile`` when the
host supports it. Throughput is reported in GB/s of float32 model input: for the WEin the
input is the time-domain window, and the rate of *new* stream data is that divided by the
window/hop overlap factor.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch

from .models.dspn import TemplateDSPN
from .models.wein import WEin
from .stft import STFT, real_bins


# ------------------------------------------------------------------ deep books
def deepen_book(lob: np.ndarray, levels: int, seed: int = 0) -> np.ndarray:
    """Extend a (N, 40) 10-level book to (N, 4 * levels); levels <= 10 are returned as is."""
    if levels <= 10:
        return lob[:, :4 * levels].copy()
    rng = np.random.default_rng(seed)
    n = len(lob)
    out = np.empty((n, 4 * levels))
    out[:, :40] = lob
    ask_gap = np.maximum(lob[:, 36] - lob[:, 32], 1e-6)
    bid_gap = np.maximum(lob[:, 34] - lob[:, 38], 1e-6)
    vol_pool_a, vol_pool_b = lob[:, 37], lob[:, 39]
    for lvl in range(10, levels):
        c = 4 * lvl
        out[:, c] = out[:, c - 4] + ask_gap * rng.lognormal(0.0, 0.2, n)
        out[:, c + 2] = out[:, c - 2] - bid_gap * rng.lognormal(0.0, 0.2, n)
        out[:, c + 1] = vol_pool_a[rng.integers(0, n, n)]
        out[:, c + 3] = vol_pool_b[rng.integers(0, n, n)]
    return out


def relative_features(book: np.ndarray) -> np.ndarray:
    """Standardised relative features of a deep book: prices in bps from the mid, log volumes,
    and the mid return (4L + 1 columns), as in :func:`lobpc.data.make_features`."""
    mid = 0.5 * (book[:, 0] + book[:, 2])
    f = np.empty((len(book), book.shape[1] + 1))
    f[:, 0::4][:, :book.shape[1] // 4] = (book[:, 0::4] / mid[:, None] - 1) * 1e4
    f[:, 2::4][:, :book.shape[1] // 4] = (1 - book[:, 2::4] / mid[:, None]) * 1e4
    f[:, 1:book.shape[1]:4] = np.log1p(book[:, 1::4] / (np.median(book[:, 1::4], 0) + 1e-12))
    f[:, 3:book.shape[1]:4] = np.log1p(book[:, 3::4] / (np.median(book[:, 3::4], 0) + 1e-12))
    f[:, -1] = np.r_[0.0, np.diff(np.log(mid))] * 1e4
    f = (f - f.mean(0)) / (f.std(0) + 1e-8)
    return f.astype(np.float32)


# --------------------------------------------------------------- workloads
class DSPNWindows(torch.nn.Module):
    def __init__(self, model: TemplateDSPN):
        super().__init__()
        self.m = model

    def forward(self, x: torch.Tensor, miss: torch.Tensor) -> torch.Tensor:
        return self.m.log_prob(x, miss)


class WEinSpectra(torch.nn.Module):
    """STFT of every channel of (B, T, C) windows, then the WEin log-likelihood."""

    def __init__(self, wein: WEin, stft: STFT):
        super().__init__()
        self.wein, self.stft = wein, stft

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = self.stft(x.transpose(1, 2))  # (B, C, nF, nb, 2)
        return self.wein.log_prob(d.flatten(1, 3))


class DSPNStreams(torch.nn.Module):
    """One per-tick filter update for B streams: (posterior, tick, mask) -> new posterior."""

    def __init__(self, model: TemplateDSPN):
        super().__init__()
        self.m = model

    def forward(self, post: torch.Tensor, x: torch.Tensor, miss: torch.Tensor) -> torch.Tensor:
        return self.m.step(post, x, miss)[0]


def make_wein(n_channels: int, window: int, stft: STFT, cfg: dict, seed: int = 0) -> WEin:
    nf = (window - stft.tw) // stft.stride + 1
    n_vars = n_channels * nf * stft.n_bins
    real = real_bins(stft.tw).repeat(n_channels * nf)
    return WEin(n_vars, real, k=cfg["k"], depth=cfg["depth"], n_reps=cfg["n_reps"], seed=seed)


# ---------------------------------------------------------------- timing
def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def time_fn(fn, args, reps: int, warmup: int, dev) -> float:
    """Median seconds per call."""
    with torch.no_grad():
        for _ in range(warmup):
            fn(*args)
        _sync(dev)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn(*args)
            _sync(dev)
            ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def cuda_graph(module: torch.nn.Module, args: tuple):
    """Capture ``module(*args)`` as a CUDA graph; returns a replay function with static inputs."""
    static_in = [a.clone() for a in args]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(3):
            module(*static_in)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        static_out = module(*static_in)

    def replay(*new_args):
        for buf, a in zip(static_in, new_args):
            if buf.data_ptr() != a.data_ptr():
                buf.copy_(a)
        g.replay()
        return static_out

    return replay, static_in


def rel_error(a: torch.Tensor, ref: torch.Tensor) -> float:
    return float(((a.double() - ref).abs() / ref.abs().clamp_min(1.0)).max())


def benchmark_workload(name: str, module: torch.nn.Module, args: tuple, n_bytes: int, *, dev,
                       reps: int, warmup: int, try_compile: bool, log=print) -> dict:
    """Time eager / CUDA graph / torch.compile execution; float32 error against float64."""
    out = {"workload": name, "input_bytes": int(n_bytes)}
    module = module.to(dev).eval()
    n_ref = min(len(args[0]), 64)  # float64 reference on the first items keeps memory bounded
    with torch.no_grad():
        ref_mod = copy.deepcopy(module).double()
        ref = ref_mod(*[(a.double() if a.is_floating_point() else a)[:n_ref] for a in args])
        y32 = module(*args)
    out["max_rel_err_fp32"] = rel_error(y32[:n_ref], ref)
    del ref_mod
    t = time_fn(module, args, reps, warmup, dev)
    out["eager"] = {"seconds": t, "gb_per_s": n_bytes / t / 1e9}
    log(f"[engine] {name}: eager {n_bytes / t / 1e9:.3f} GB/s ({t * 1e3:.2f} ms)")
    if dev.type == "cuda":
        try:
            replay, static_in = cuda_graph(module, args)
            yg = replay(*args)
            agree = float((yg - y32).abs().max())
            t = time_fn(replay, tuple(static_in), reps, warmup, dev)
            out["cuda_graph"] = {"seconds": t, "gb_per_s": n_bytes / t / 1e9, "max_abs_diff_vs_eager": agree}
            log(f"[engine] {name}: CUDA graph {n_bytes / t / 1e9:.3f} GB/s ({t * 1e3:.2f} ms)")
        except Exception as exc:
            out["cuda_graph"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            log(f"[engine] {name}: CUDA graph failed: {out['cuda_graph']['error']}")
    if try_compile:
        try:
            comp = torch.compile(module, dynamic=False)
            with torch.no_grad():
                yc = comp(*args)
            t = time_fn(comp, args, reps, warmup, dev)
            out["compile"] = {"seconds": t, "gb_per_s": n_bytes / t / 1e9,
                              "max_abs_diff_vs_eager": float((yc - y32).abs().max())}
            log(f"[engine] {name}: torch.compile {n_bytes / t / 1e9:.3f} GB/s ({t * 1e3:.2f} ms)")
        except Exception as exc:
            out["compile"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            log(f"[engine] {name}: torch.compile unavailable: {out['compile']['error'][:120]}")
    modes = [m for m in ("eager", "cuda_graph", "compile") if "gb_per_s" in out.get(m, {})]
    best = max(modes, key=lambda m: out[m]["gb_per_s"])
    out["best_mode"], out["best_gb_per_s"] = best, out[best]["gb_per_s"]
    return out


def peak_memory_gb(dev) -> float:
    if dev.type != "cuda":
        return float("nan")
    return torch.cuda.max_memory_allocated(dev) / 1e9


def reset_peak(dev) -> None:
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.empty_cache()


__all__ = ["deepen_book", "relative_features", "DSPNWindows", "WEinSpectra", "DSPNStreams", "make_wein",
           "benchmark_workload", "cuda_graph", "time_fn", "rel_error", "peak_memory_gb", "reset_peak"]
