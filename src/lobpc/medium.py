"""Medium milestone: unrolled DSPN + predictive Whittle network vs. DeepLOB and GRU on FI-2010.

Usage:
    python -m lobpc.medium --config configs/medium.yaml --data-dir data/raw --out runs/medium

Module A (time domain): a template DSPN over windows of the 41 relative book features,
with structure learned by Algorithms 1-3 of Melibari et al. (2016). It classifies the
FI-2010 direction labels (horizons of 10, 50 and 100 events) from the exact posterior of
its top node, scores log p(x_O) exactly, and imputes missing ticks by their exact
conditional means for Module B.

Module B (spectral domain): a PWN. A WEin (Whittle einsum network) is fitted by EM on the
STFT coefficients of ground-truth (context, future) mid-price-return pairs; a spectral GRU
is trained once with plain MSE and once with WFLoss; LLRS is calibrated on training pairs.

Baselines: DeepLOB and a 2-layer GRU (128 units) trained with inverse-frequency weighted
cross-entropy, fed mean-imputed, forward-filled or DSPN-imputed inputs.

Every model is trained on clean days 1-7. For each masking regime (0-50% random or burst)
one mask over the raw test book is shared by all models; features are derived from the
masked book, so no input reveals a missing entry.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import yaml

from . import latency
from .data import (ASK_PRICE_COLS, BID_PRICE_COLS, HORIZONS, N_LOB, FeatureScaler,
                   load_splits, make_features, masked_features)
from .masking import forward_fill, make_mask, parse_regimes
from .metrics import auroc, brier, class_loglik, ece, macro_f1
from .models.deep import (Batcher, DeepLOB, GRUClassifier, SpectralGRU, fit, predict_proba,
                          weighted_ce)
from .models.dspn import (TemplateDSPN, check_template_invariance, check_unrolled, learn_structure,
                          template_graph)
from .models.wein import WEin
from .pwn import (LLRS, WhittleLayout, frame_cwll, smoothed_from_path, warmup_beta, wf_loss)
from .stft import STFT, n_frames

DEFAULTS: dict = {
    "seed": 0,
    "device": "auto",
    "val_fraction": 0.1,
    "window": 100,                     # T = T_x snapshots of context for every model
    "label_horizons": [1, 5, 10],      # FI-2010 label columns: 10, 50, 100 events
    "regimes": ["clean", "random-10", "random-20", "random-30", "random-40", "random-50",
                "burst-10", "burst-20", "burst-30", "burst-40", "burst-50"],
    "burst": {"mean_length": 10, "group": "level"},
    "eval_stride": 4,
    "max_train_windows": 150000,
    "max_val_windows": 20000,
    "dspn": {"k_grid": [4, 8, 16, 32], "n_comp": 2, "search_iters": 6, "std_min": 0.05,
             "std_max": 3.0, "structure_train_windows": 20000, "structure_window": 50,
             "structure_epochs": 6, "search_epochs": 2, "structure_lr": 0.01, "epochs": 12, "batch_size": 256,
             "lr": 0.003, "patience": 4, "gen_weight": 1.0},
    "deeplob": {"epochs": 12, "batch_size": 256, "lr": 0.001, "patience": 3},
    "gru": {"hidden": 128, "layers": 2, "epochs": 12, "batch_size": 256, "lr": 0.001, "patience": 3},
    "pwn": {"ty": 16, "tw": 8, "stride": 4, "sigma": 0.4, "channels": "returns-spread-imbalance",
            "n_ctx_pc": 6, "wein": {"k": 8, "depth": 3, "n_reps": 8, "epochs": 20, "batch_size": 512,
                                    "step": 0.05, "patience": 3, "min_var": 1e-4, "max_var": 25.0},
            "srnn": {"hidden": 128, "layers": 2, "dropout": 0.1, "epochs": 15, "batch_size": 256,
                     "lr": 0.002, "patience": 4, "warmup_epochs": 3, "rescale": True},
            "outlier_sigma": 3.0, "tail_quantile": 0.9,
            "inject": {"rate": 0.0, "scale": 10.0}},
    "latency": {"ticks": 10000, "warmup": 500, "try_compile": True, "regime": "random-30"},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | None) -> dict:
    if path is None:
        return copy.deepcopy(DEFAULTS)
    with open(path) as fh:
        return _merge(DEFAULTS, yaml.safe_load(fh))


class Logger:
    def __init__(self, path: Path):
        self.fh = open(path, "a", buffering=1)

    def __call__(self, *msg) -> None:
        line = " ".join(str(m) for m in msg)
        print(line, flush=True)
        self.fh.write(line + "\n")


# ------------------------------------------------------------------------ data
def _labels(stream, cols) -> np.ndarray:
    """FI-2010 classes 1 up / 2 stationary / 3 down -> 0 / 1 / 2."""
    return (stream.labels[:, cols] - 1).astype(np.int64)


def _future(r: np.ndarray, idx: np.ndarray, ty: int) -> np.ndarray:
    return r[idx[:, None] + np.arange(1, ty + 1)[None]]


def _valid(stream, window: int, ty: int) -> np.ndarray:
    """Window ends t with [t-window+1, t+ty] inside one block and every target defined."""
    n = len(stream)
    t = np.arange(window - 1, n - ty)
    ok = (stream.seg[t - window + 1] == stream.seg[t]) & (stream.seg[t + ty] == stream.seg[t])
    ok &= ~np.isnan(stream.y[t]).any(axis=1)
    return t[ok]


def _channels(x: np.ndarray, kind: str) -> np.ndarray:
    """SRNN input channels from standardised features: return, spread, level-1 imbalance."""
    ret = x[..., N_LOB]
    if kind == "returns":
        return ret[..., None]
    spread = x[..., ASK_PRICE_COLS[0]] + x[..., BID_PRICE_COLS[0]]
    imb = x[..., 1] - x[..., 3]  # log ask volume - log bid volume at level 1 (standardised)
    return np.stack([ret, spread, imb], -1)


def class_weights(labels: np.ndarray) -> np.ndarray:
    """Inverse-frequency weights per horizon, normalised to mean 1 over samples."""
    w = np.zeros((labels.shape[1], 3))
    for h in range(labels.shape[1]):
        cnt = np.bincount(labels[:, h], minlength=3).astype(float)
        w[h] = len(labels) / (3 * np.maximum(cnt, 1))
    return w


def tune_thresholds(pred: np.ndarray, labels: np.ndarray) -> list[tuple[float, float]]:
    """Per horizon, thresholds (down, up) on a point forecast maximising validation Macro-F1."""
    out = []
    for h in range(pred.shape[1]):
        p = pred[:, h]
        lo_c = np.quantile(p, np.linspace(0.01, 0.5, 25))
        hi_c = np.quantile(p, np.linspace(0.5, 0.99, 25))
        best, arg = -1.0, (lo_c[0], hi_c[-1])
        for lo in lo_c:
            for hi in hi_c:
                if hi <= lo:
                    continue
                f1 = macro_f1(labels[:, h], _classify(p, lo, hi))
                if f1 > best:
                    best, arg = f1, (float(lo), float(hi))
        out.append(arg)
    return out


def _classify(p: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.where(p > hi, 0, np.where(p < lo, 2, 1))


def class_metrics(labels: np.ndarray, proba: np.ndarray | None, pred: np.ndarray | None = None) -> dict:
    """Macro-F1 / accuracy per horizon and averaged; LL / Brier / ECE when proba is given."""
    pred = proba.argmax(-1) if pred is None else pred
    h = labels.shape[1]
    out = {"macro_f1": float(np.mean([macro_f1(labels[:, i], pred[:, i]) for i in range(h)])),
           "accuracy": float(np.mean(labels == pred))}
    for i in range(h):
        out[f"f1_h{i}"] = macro_f1(labels[:, i], pred[:, i])
    if proba is not None:
        out["class_ll"] = float(np.mean([class_loglik(labels[:, i], proba[:, i]) for i in range(h)]))
        out["brier"] = float(np.mean([brier(labels[:, i], proba[:, i]) for i in range(h)]))
        out["ece"] = float(np.mean([ece(labels[:, i], proba[:, i]) for i in range(h)]))
    return out


# --------------------------------------------------------------------- runner
def run(cfg: dict) -> dict:
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "log.txt")
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if cfg["device"] == "auto" and torch.cuda.is_available()
                       else ("cpu" if cfg["device"] == "auto" else cfg["device"]))
    log(f"device={dev} torch={torch.__version__} config={json.dumps(cfg)}")
    t_start = time.time()
    summary: dict = {"config": cfg}

    # ---------------------------------------------------------------- data
    train, val, test = load_splits(cfg["data_dir"], cfg["val_fraction"], HORIZONS)
    hcols = [HORIZONS.index(h) for h in cfg["label_horizons"]]
    window, pw = int(cfg["window"]), cfg["pwn"]
    ty = int(pw["ty"])
    stft = STFT(int(pw["tw"]), int(pw["stride"]), float(pw["sigma"]))
    n_ctx_frames, n_out = n_frames(window, stft.tw, stft.stride), n_frames(ty, stft.tw, stft.stride)

    f_train = make_features(train.lob, train.seg)
    scaler = FeatureScaler().fit(f_train)
    x_train, x_val = scaler.transform(f_train), scaler.transform(make_features(val.lob, val.seg))
    r_mean, r_std = float(scaler.mean_[N_LOB]), float(scaler.std_[N_LOB])
    lab_train, lab_val, lab_test = _labels(train, hcols), _labels(val, hcols), _labels(test, hcols)
    idx_train = _valid(train, window, ty)
    idx_val = _valid(val, window, ty)
    idx_test = _valid(test, window, ty)[::int(cfg["eval_stride"])]
    rng = np.random.default_rng(seed)
    if cfg["max_val_windows"] and len(idx_val) > cfg["max_val_windows"]:
        idx_val = np.sort(rng.choice(idx_val, cfg["max_val_windows"], replace=False))
    cw = class_weights(lab_train[idx_train])
    cw_t = torch.as_tensor(cw, dtype=torch.float32, device=dev)
    prior = np.stack([np.bincount(lab_train[idx_train][:, i], minlength=3) / len(idx_train)
                      for i in range(len(hcols))])
    summary["data"] = {"train_windows": int(len(idx_train)), "val_windows": int(len(idx_val)),
                       "test_windows": int(len(idx_test)), "train_class_prior": prior.tolist(),
                       "class_weights": cw.tolist(), "n_features": int(x_train.shape[1])}
    log(f"[data] {summary['data']}")
    max_tr = cfg["max_train_windows"]

    # ---------------------------------------------------------------- DSPN
    dc = cfg["dspn"]
    n_feat = x_train.shape[1]

    def make_dspn(k: int, horizons: int = len(hcols)) -> TemplateDSPN:
        m = TemplateDSPN(n_feat, k, dc["n_comp"], n_horizons=horizons, std_min=dc["std_min"],
                         std_max=dc["std_max"], seed=seed).to(dev)
        m.init_from_data(x_train, seed)
        return m

    t0 = time.time()
    sw = int(dc["structure_window"])
    s_idx = _valid(train, sw, 0)
    s_tr = Batcher(x_train, lab_train, s_idx, sw, dev, torch.long, dc["structure_train_windows"], seed)
    s_va = Batcher(x_val, lab_val, _valid(val, sw, 0), sw, dev, torch.long, 5000, seed)
    corr = np.corrcoef(x_train[rng.choice(len(x_train), min(50000, len(x_train)), replace=False)].T)
    zero_cw = torch.zeros_like(cw_t)  # the structure search scores the generative part only
    fit_kw = {"epochs": dc["structure_epochs"], "batch_size": dc["batch_size"],
              "lr": dc.get("structure_lr", dc["lr"]),
              "patience": 2, "class_weight": zero_cw}
    search_kw = dict(fit_kw, epochs=dc["search_epochs"], patience=1)
    dspn, trace = learn_structure(make_dspn, s_tr, s_va, corr, k_grid=dc["k_grid"],
                                  search_iters=dc["search_iters"], fit_kw=fit_kw,
                                  search_fit_kw=search_kw, seed=seed, log=log)
    trace["seconds"] = time.time() - t0
    inv = check_template_invariance(*template_graph(dspn))
    trace["invariance"] = inv
    trace["unrolled_valid"] = {t: bool(check_unrolled(dspn, t)) for t in (1, 2, 3, 5)}
    trace["final_blocks"] = [[len(b) for b in dspn.blocks(j)] for j in range(dspn.n_states)]
    log(f"[structure] K={dspn.n_states} invariance={inv} unrolled={trace['unrolled_valid']}")
    tr_b = Batcher(x_train, lab_train, idx_train, window, dev, torch.long, max_tr, seed)
    va_b = Batcher(x_val, lab_val, idx_val, window, dev, torch.long)
    dspn.history = []
    dspn.fit(tr_b, va_b, gen_weight=dc["gen_weight"], class_weight=cw_t, epochs=dc["epochs"],
             batch_size=dc["batch_size"], lr=dc["lr"], patience=dc["patience"], log=log, name="dspn")
    dspn.eval()
    trace["final_history"] = dspn.history
    trace["circuit_size_T"] = dspn.circuit_size(window)
    summary["dspn"] = trace
    log(f"[dspn] trained in {time.time() - t0:.0f}s, |C| over T={window}: {trace['circuit_size_T']}")

    # ------------------------------------------------------------ baselines
    cls_models = {}
    for name, ctor, hp in [("DeepLOB", lambda: DeepLOB(n_feat, len(hcols)), cfg["deeplob"]),
                           ("GRU", lambda: GRUClassifier(n_feat, len(hcols), cfg["gru"]["hidden"],
                                                         cfg["gru"]["layers"]), cfg["gru"])]:
        t0 = time.time()
        torch.manual_seed(seed)
        model = ctor().to(dev)
        hist = fit(model, tr_b, va_b, lambda m, w, y, p: weighted_ce(m(w), y, cw_t),
                   epochs=hp["epochs"], batch_size=hp["batch_size"], lr=hp["lr"],
                   patience=hp["patience"], name=name, log=log)
        model.eval()
        cls_models[name] = model
        summary[name] = {"history": hist, "seconds": time.time() - t0,
                         "params": int(sum(p.numel() for p in model.parameters()))}

    # ------------------------------------------------------------------ PWN
    t0 = time.time()
    x_pwn = x_train
    inj = pw.get("inject", {}) or {}
    if inj.get("rate", 0) > 0:  # corrupt the training feed with bad ticks (robustness study)
        x_pwn = x_train.copy()
        bad = rng.random(len(x_pwn)) < inj["rate"]
        x_pwn[bad, N_LOB] += inj["scale"] * rng.choice([-1.0, 1.0], bad.sum())
        summary["pwn_injected_ticks"] = int(bad.sum())
        log(f"[pwn] injected {bad.sum()} bad ticks (+-{inj['scale']} sd) into the training returns")
    ch_train, ch_val = _channels(x_pwn, pw["channels"]), _channels(x_val, pw["channels"])
    r_train_std, r_val_std = x_pwn[:, N_LOB], x_val[:, N_LOB]
    layout = WhittleLayout(stft, int(pw["n_ctx_pc"]), n_out)

    def gt_pairs(r_std, idx):
        ctx = torch.as_tensor(r_std[idx[:, None] + np.arange(-window + 1, 1)[None]], device=dev)
        fut = torch.as_tensor(_future(r_std, idx, ty), device=dev)
        return stft(ctx), stft(fut)

    wtr_idx = idx_train if not max_tr or len(idx_train) <= max_tr else np.sort(
        rng.choice(idx_train, max_tr, replace=False))
    c_tr, f_tr = gt_pairs(r_train_std, wtr_idx)
    c_va, f_va = gt_pairs(r_val_std, idx_val)
    wc = pw["wein"]
    wein = WEin(layout.n_vars, layout.real_vars, k=wc["k"], depth=wc["depth"], n_reps=wc["n_reps"],
                min_var=wc["min_var"], max_var=wc["max_var"], seed=seed).to(dev)
    d_tr, d_va = layout.assemble(c_tr, f_tr), layout.assemble(c_va, f_va)
    wein.init_from_data(d_tr, seed)
    wein.fit_em(d_tr, d_va, epochs=wc["epochs"], batch_size=wc["batch_size"], step=wc["step"],
                patience=wc["patience"], log=log)
    train_fc = torch.cat([frame_cwll(wein, layout, c_tr[s:s + 4096], f_tr[s:s + 4096])
                          for s in range(0, len(c_tr), 4096)]).cpu().numpy()
    llrs = LLRS(stft, ty).fit(train_fc)
    summary["wein"] = {"history": wein.history, "train_ll_final": wein.mean_log_prob(d_tr),
                       "val_ll_final": wein.mean_log_prob(d_va), "circuit_size": wein.circuit_size(),
                       "n_vars": layout.n_vars, "seconds": time.time() - t0}

    # target of the SRNN: the standardised future returns
    sc = pw["srnn"]
    srnn_tr = Batcher(ch_train, r_train_std, wtr_idx, window, dev)
    srnn_va = Batcher(ch_val, r_val_std, idx_val, window, dev)
    offs_f = torch.arange(1, ty + 1, device=dev)

    def fut_of(batcher, w_idx_t):
        return batcher.target[w_idx_t[:, None] + offs_f]

    class FutBatcher:
        """Serves (context channels, future return path) pairs."""

        def __init__(self, b: Batcher):
            self.b = b

        def __len__(self):
            return len(self.b)

        def batches(self, batch_size, shuffle):
            n = len(self.b.idx)
            order = torch.randperm(n, device=dev) if shuffle else torch.arange(n, device=dev)
            for s in range(0, n, batch_size):
                t = self.b.idx[order[s:s + batch_size]]
                yield self.b.x[t[:, None] + self.b.offs], fut_of(self.b, t)

    srnn_tr_f, srnn_va_f = FutBatcher(srnn_tr), FutBatcher(srnn_va)
    srnns = {}
    for variant in ("MSE", "WFLoss"):
        torch.manual_seed(seed)
        model = SpectralGRU(ch_train.shape[1], stft, n_ctx_frames, n_out, sc["hidden"], sc["layers"],
                            sc["dropout"]).to(dev)

        def loss_fn(m, w, y, progress, variant=variant):
            d_hat = m(w)
            se = ((stft.inverse(d_hat) - y) ** 2).mean(-1)
            if variant == "MSE":
                return se.mean()
            with torch.no_grad():  # WFLoss weights are constants for the gradient
                ctx = stft(w[..., 0])  # returns channel
                ll = wein.cond_log_prob(layout.assemble(ctx, d_hat.detach()), layout.target.to(dev))
            beta = warmup_beta(progress, sc["warmup_epochs"])
            return (1 - beta) * se.mean() + beta * wf_loss(se, ll, sc["rescale"])

        hist = fit(model, srnn_tr_f, srnn_va_f, loss_fn, epochs=sc["epochs"], batch_size=sc["batch_size"],
                   lr=sc["lr"], patience=sc["patience"], name=f"SRNN-{variant}", log=log,
                   val_metric=lambda m, w, y: ((m.path(w) - y) ** 2).mean())
        model.eval()
        srnns[variant] = model
        summary[f"SRNN-{variant}"] = {"history": hist,
                                      "params": int(sum(p.numel() for p in model.parameters()))}
    # classification thresholds for the PWN's point forecasts, tuned on clean validation
    with torch.no_grad():
        thr = {}
        for variant, model in srnns.items():
            paths = torch.cat([model.path(w) for w, _ in srnn_va_f.batches(4096, False)]).cpu().numpy()
            y_hat = smoothed_from_path(paths * r_std + r_mean, cfg["label_horizons"])
            thr[variant] = tune_thresholds(y_hat, lab_val[idx_val])
    summary["pwn_thresholds"] = thr
    summary["pwn_seconds"] = time.time() - t0

    # ----------------------------------------------------------- evaluation
    regimes = parse_regimes(cfg["regimes"])
    f_test_clean = make_features(test.lob, test.seg)
    r_test_raw = f_test_clean[:, N_LOB]  # clean future returns (bps) are the forecast targets
    fut_raw = _future(r_test_raw, idx_test, ty)
    tail_thr = pw["outlier_sigma"] * float(np.nanstd(f_train[:, N_LOB]))
    outlier = np.abs(fut_raw).max(1) > tail_thr
    y_test = test.y[idx_test][:, hcols]
    labels = lab_test[idx_test]
    summary["test_outlier_fraction"] = float(outlier.mean())
    rows, pwn_rows, llrs_rows, per_sample = [], [], [], {}
    offs = torch.arange(-window + 1, 1, device=dev)
    it = torch.as_tensor(idx_test, device=dev)
    bs = 512
    for reg in regimes:
        t0 = time.time()
        rseed = seed * 1000 + zlib.crc32(reg.name.encode()) % 1000
        mask = make_mask(reg, len(test), N_LOB, rseed, cfg["burst"]["mean_length"], cfg["burst"]["group"])
        xm = scaler.transform(masked_features(test.lob, test.seg, mask))
        miss_all = np.isnan(xm)
        x_ff = forward_fill(np.nan_to_num(xm), miss_all, test.seg)
        xm_t = torch.as_tensor(xm, device=dev)
        xff_t = torch.as_tensor(x_ff, device=dev)
        acc = {k: [] for k in ["dspn_proba", "dspn_logp", "n_obs"]}
        for name in cls_models:
            for strat in ("mean", "ffill", "dspn"):
                acc[f"{name}|{strat}"] = []
        for variant in srnns:
            for strat in ("mean", "dspn"):
                acc[f"SRNN-{variant}|{strat}|path"] = []
                acc[f"SRNN-{variant}|{strat}|fcwll"] = []
        with torch.no_grad():
            for s in range(0, len(it), bs):
                tt = it[s:s + bs, None] + offs
                w = xm_t[tt]
                miss = torch.isnan(w)
                logp, post = dspn.filter(w, miss)
                acc["dspn_proba"].append(dspn.class_log_prob(post).exp().cpu())
                acc["dspn_logp"].append(logp.cpu())
                acc["n_obs"].append((~miss).sum((1, 2)).cpu())
                inputs = {"mean": torch.nan_to_num(w), "ffill": xff_t[tt], "dspn": dspn.posterior_mean(w, miss)}
                for name, model in cls_models.items():
                    for strat, inp in inputs.items():
                        acc[f"{name}|{strat}"].append(torch.softmax(model(inp), -1).cpu())
                for variant, model in srnns.items():
                    for strat in ("mean", "dspn"):
                        ch = _channels_t(inputs[strat], pw["channels"])
                        d_hat = model(ch)
                        acc[f"SRNN-{variant}|{strat}|path"].append(stft.inverse(d_hat).cpu())
                        ctx = stft(ch[..., 0])
                        acc[f"SRNN-{variant}|{strat}|fcwll"].append(frame_cwll(wein, layout, ctx, d_hat).cpu())
        cat = {k: torch.cat(v).double().numpy() for k, v in acc.items()}
        base = {"regime": reg.name, "regime_label": reg.label,
                "missing_rate": float(mask.mean()), "feature_missing_rate": float(miss_all.mean())}
        # Module A: DSPN with exact marginalisation
        r = dict(base, model="DSPN", strategy="exact marginalisation",
                 logp_per_tick=float(np.mean(cat["dspn_logp"]) / window),
                 logp_per_obs=float(np.sum(cat["dspn_logp"]) / np.sum(cat["n_obs"])))
        r.update(class_metrics(labels, cat["dspn_proba"]))
        rows.append(r)
        dspn_row = r
        for name in cls_models:
            for strat in ("mean", "ffill", "dspn"):
                r = dict(base, model=name, strategy={"mean": "mean imputation", "ffill": "forward fill",
                                                      "dspn": "DSPN posterior mean"}[strat])
                r.update(class_metrics(labels, cat[f"{name}|{strat}"]))
                rows.append(r)
        # Module B: PWN forecasts
        for variant in srnns:
            for strat in ("mean", "dspn"):
                path = cat[f"SRNN-{variant}|{strat}|path"] * r_std + r_mean  # bps
                err = path - fut_raw
                y_hat = smoothed_from_path(path, cfg["label_horizons"])
                pred = np.stack([_classify(y_hat[:, h], *thr[variant][h]) for h in range(len(hcols))], 1)
                fc = cat[f"SRNN-{variant}|{strat}|fcwll"]
                sc_steps = llrs.steps(fc)
                abs_e = np.abs(err)
                sample_err = abs_e.mean(1)
                tail = sample_err > np.quantile(sample_err, pw["tail_quantile"])
                step_tail = abs_e > np.quantile(abs_e, pw["tail_quantile"])
                strat_name = "mean imputation" if strat == "mean" else "DSPN posterior mean"
                pr = dict(base, model=f"PWN (SRNN-{variant})", strategy=strat_name,
                          mse_path=float(np.mean(err ** 2)), mae_path=float(abs_e.mean()),
                          mse_normal=float(np.mean(err[~outlier] ** 2)),
                          mae_normal=float(abs_e[~outlier].mean()),
                          mse_outlier=float(np.mean(err[outlier] ** 2)) if outlier.any() else float("nan"),
                          mae_outlier=float(abs_e[outlier].mean()) if outlier.any() else float("nan"),
                          median_ae=float(np.median(abs_e)),
                          mae_y_x1e4=float(np.mean(np.abs(y_hat - y_test)) * 1e4))
                pwn_rows.append(pr)
                cr = dict(base, model=f"PWN (SRNN-{variant})", strategy=strat_name)
                cr.update(class_metrics(labels, None, pred))
                rows.append(cr)
                lr_ = dict(base, model=f"PWN (SRNN-{variant})", strategy=strat_name,
                           llrs_mean=float(sc_steps.mean()),
                           llrs_frac_ge1=float((sc_steps >= 1).mean()),
                           auroc_tail_sample=auroc(sc_steps.max(1), tail),
                           auroc_tail_step=auroc(sc_steps.ravel(), step_tail.ravel()),
                           auroc_outlier=auroc(sc_steps.max(1), outlier),
                           spearman_err=float(_spearman(sc_steps.max(1), sample_err)))
                llrs_rows.append(lr_)
                if reg.kind == "clean" and strat == "mean":
                    per_sample[variant] = {"llrs_max": sc_steps.max(1), "abs_err": sample_err,
                                           "path": path}
        log(f"[eval] {reg.name}: {time.time() - t0:.0f}s, "
            f"DSPN F1 {dspn_row['macro_f1']:.3f} log p/tick {dspn_row['logp_per_tick']:.3f}")

    # ---------------------------------------------------------------- latency
    lc = cfg["latency"]
    lat_reg = next((g for g in regimes if g.name == lc["regime"]), regimes[0])
    mask = make_mask(lat_reg, len(test), N_LOB, seed + 7, cfg["burst"]["mean_length"], cfg["burst"]["group"])
    xm = scaler.transform(masked_features(test.lob, test.seg, mask))[: lc["ticks"] + lc["warmup"]]
    summary["latency"] = latency.benchmark(dspn, xm, np.isnan(xm), warmup=lc["warmup"],
                                           try_compile=lc["try_compile"], log=log)
    summary["latency"]["regime"] = lat_reg.name
    summary["seconds"] = time.time() - t_start

    # ---------------------------------------------------------------- outputs
    from .medium_report import write_medium_reports

    np.savez_compressed(out_dir / "per_sample_clean.npz", outlier=outlier, fut=fut_raw,
                        **{f"{v}_{k}": a for v, d in per_sample.items() for k, a in d.items()})
    write_medium_reports(out_dir, rows, pwn_rows, llrs_rows, summary, log)
    log(f"done in {summary['seconds'] / 60:.1f} min")
    return {"classification": rows, "pwn": pwn_rows, "llrs": llrs_rows, "summary": summary}


def _channels_t(x: torch.Tensor, kind: str) -> torch.Tensor:
    ret = x[..., N_LOB]
    if kind == "returns":
        return ret[..., None]
    spread = x[..., int(ASK_PRICE_COLS[0])] + x[..., int(BID_PRICE_COLS[0])]
    return torch.stack([ret, spread, x[..., 1] - x[..., 3]], -1)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).statistic)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="runs/medium")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg["data_dir"], cfg["out_dir"] = args.data_dir, args.out
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.device:
        cfg["device"] = args.device
    run(cfg)


if __name__ == "__main__":
    main()
