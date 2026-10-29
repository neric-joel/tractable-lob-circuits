"""Baseline experiment: train on clean FI-2010 days 1-7, evaluate on days 8-10 under masking.

Usage:
    python -m lobpc.experiment --config configs/baseline.yaml --data-dir data/raw --out runs/baseline

All models are trained once on clean data. For every masking regime a single mask over the
raw test book is drawn and shared by all models; features are derived from the masked book,
so no input carries information about a missing entry. Every model is scored on the same
evaluation indices.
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

from .data import (HORIZONS, N_LOB, FeatureScaler, TargetScaler, gather_windows, load_splits,
                   make_features, masked_features, valid_indices)
from .masking import impute, make_mask, parse_regimes
from .metrics import (empirical_interval_logprob, gaussian_interval_logprob,
                      laplace_interval_logprob, mae, rec_auc, rec_eps_max)
from .models import GRUGBN, GRURegressor, NaiveBayesRegressor, StaticPC, fit_neural
from .models.neural import WindowBatcher
from .report import write_reports

DEFAULTS: dict = {
    "seed": 0,
    "device": "auto",
    "val_fraction": 0.1,
    "features": "relative",
    "point_estimate": "median",
    "nll_resolution": 1e-5,
    "regimes": ["clean", "random-10", "random-20", "random-30", "burst-10", "burst-20", "burst-30"],
    "burst": {"mean_length": 10, "group": "level"},
    "strategies": ["mean", "ffill"],
    "pc": {"window": 1, "region_graph": "chow-liu-tree", "num_units": 64,
           "sum_product_layer": "cp", "std_min": 0.05, "std_max": 2.0, "y_std_min": 0.01, "epochs": 40,
           "batch_size": 1024, "lr": 0.01, "cond_weight": 1.0, "patience": 4,
           "max_train": None},
    "gnb": {"n_bins": 10, "var_smoothing": 0.001, "min_std": 0.01},
    "rnn": {"window": 10, "hidden": 64, "epochs": 20, "batch_size": 512, "lr": 0.001,
            "patience": 3, "min_std": 0.05},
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


def _flat(x: np.ndarray, idx: np.ndarray, window: int) -> np.ndarray:
    return gather_windows(x, idx, window).reshape(len(idx), -1)


class Scorer:
    """Turns standardised predictions into the reported metrics (raw return units).

    MAE and REC use the point forecast (the predictive median by default, the
    Bayes-optimal point estimate under absolute error); RMSE uses the expected
    prediction E[y | evidence].
    """

    def __init__(self, ts: TargetScaler, y_raw: np.ndarray, eps_max: np.ndarray):
        self.ts, self.y_raw, self.eps_max = ts, y_raw, eps_max

    def __call__(self, pred: dict) -> dict:
        point = self.ts.inverse(pred["point"])
        mean = self.ts.inverse(pred["mean"])
        mae_h = mae(self.y_raw, point) * 1e4
        rec_h = rec_auc(self.y_raw, point, self.eps_max)
        rmse_h = np.sqrt(np.mean((self.y_raw - mean) ** 2, axis=0)) * 1e4
        logp, n_obs = pred.get("logp"), pred.get("n_obs")
        row = {"mae_x1e4": float(mae_h.mean()), "mrec_auc": float(rec_h.mean()),
               "rmse_x1e4": float(rmse_h.mean()),
               "nll_y": None if pred.get("nll") is None else float(pred["nll"]),
               "logp_xo": None if logp is None else float(np.mean(logp)),
               "logp_xo_per_dim": None if logp is None else float(np.mean(logp / np.maximum(n_obs, 1)))}
        for k, m, r in zip(HORIZONS, mae_h, rec_h):
            row[f"mae_k{k}"] = float(m)
            row[f"rec_k{k}"] = float(r)
        return row


def run(cfg: dict) -> list[dict]:
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "train.log")
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    seed = int(cfg["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if cfg["device"] == "auto" and torch.cuda.is_available()
                          else ("cpu" if cfg["device"] == "auto" else cfg["device"]))
    log(f"device={device} torch={torch.__version__}"
        + (f" gpu={torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))
    use_median = cfg["point_estimate"] == "median"

    # ------------------------------------------------------------------ data
    t0 = time.time()
    train, val, test = load_splits(cfg["data_dir"], cfg["val_fraction"])
    log(f"loaded train={len(train)} val={len(val)} test={len(test)} snapshots "
        f"({len(np.unique(train.seg))}/{len(np.unique(val.seg))}/{len(np.unique(test.seg))} blocks) "
        f"in {time.time() - t0:.1f}s")
    y_ok = train.y[~np.isnan(train.y).any(1)]
    target_stats = {"std_x1e4": (y_ok.std(0) * 1e4).tolist(),
                    "frac_abs_below_0.1bp": (np.abs(y_ok) < 1e-5).mean(0).tolist()}
    log("train targets: std (x1e-4) " + np.array2string(np.array(target_stats["std_x1e4"]), precision=3)
        + "  share |y|<0.1bp " + np.array2string(np.array(target_stats["frac_abs_below_0.1bp"]), precision=3))

    f_tr, f_va = (make_features(s.lob, s.seg, cfg["features"]) for s in (train, val))
    fs = FeatureScaler().fit(f_tr)
    x_tr, x_va = fs.transform(f_tr), fs.transform(f_va)  # test inputs are built per regime
    n_f = x_tr.shape[1]
    log(f"features={cfg['features']} ({n_f} per snapshot), point estimate={cfg['point_estimate']}")
    ts = TargetScaler().fit(train.y)
    y_tr, y_va, y_te = ts.transform(train.y), ts.transform(val.y), ts.transform(test.y)

    w_pc, w_rnn = cfg["pc"]["window"], cfg["rnn"]["window"]
    i_tr_pc, i_va_pc = valid_indices(train, w_pc), valid_indices(val, w_pc)
    i_tr_rnn, i_va_rnn = valid_indices(train, w_rnn), valid_indices(val, w_rnn)
    i_va = valid_indices(val, max(w_pc, w_rnn))
    i_te = valid_indices(test, max(w_pc, w_rnn))
    eps_max = rec_eps_max(train.y[i_tr_pc])
    log(f"eval samples={len(i_te)}  REC eps_max (x1e-4)=" + np.array2string(eps_max * 1e4, precision=2))
    n_h = len(HORIZONS)
    delta = cfg["nll_resolution"] / ts.std_  # interval half-width per horizon (standardised)
    timings: dict = {}

    # ------------------------------------------------------------ static PC
    pcc = cfg["pc"]
    if pcc.get("max_train") and len(i_tr_pc) > pcc["max_train"]:
        i_tr_pc = np.sort(np.random.default_rng(seed).choice(i_tr_pc, pcc["max_train"], replace=False))
    train_xy = np.concatenate([_flat(x_tr, i_tr_pc, w_pc), y_tr[i_tr_pc]], 1)
    val_xy = np.concatenate([_flat(x_va, i_va_pc, w_pc), y_va[i_va_pc]], 1)
    rg_rows = np.random.default_rng(seed).choice(len(train_xy), min(50_000, len(train_xy)),
                                                 replace=False)  # structure-learning sample
    pc = StaticPC(w_pc * n_f, n_h, region_graph=pcc["region_graph"], num_units=pcc["num_units"],
                  sum_product_layer=pcc["sum_product_layer"], std_min=pcc["std_min"],
                  std_max=pcc["std_max"], y_std_min=pcc["y_std_min"], rg_data=train_xy[rg_rows],
                  device=str(device), seed=seed)
    n_params = sum(p.numel() for p in pc.circuit.parameters())
    log(f"[pc] variables={pc.num_vars} parameters={n_params}")
    t0 = time.time()
    pc.fit(train_xy, val_xy, epochs=pcc["epochs"], batch_size=pcc["batch_size"], lr=pcc["lr"],
           cond_weight=pcc["cond_weight"], patience=pcc["patience"], log=log)
    timings["pc_train_s"] = time.time() - t0
    torch.save(pc.circuit.state_dict(), out / "pc.pt")

    # ------------------------------------------------------- naive Bayes
    t0 = time.time()
    gnb = NaiveBayesRegressor(**cfg["gnb"]).fit(train_xy[:, :-n_h], train_xy[:, -n_h:])
    timings["gnb_train_s"] = time.time() - t0
    log(f"[gnb] fitted in {timings['gnb_train_s']:.1f}s")

    # ------------------------------------------------------- neural models
    rc = cfg["rnn"]
    tr_b = WindowBatcher(x_tr, y_tr, i_tr_rnn, w_rnn, device)
    va_b = WindowBatcher(x_va, y_va, i_va_rnn, w_rnn, device)
    gru = GRURegressor(n_f, n_h, hidden=rc["hidden"], loss="l1" if use_median else "mse").to(device)
    t0 = time.time()
    fit_neural(gru, tr_b, va_b, epochs=rc["epochs"], batch_size=rc["batch_size"], lr=rc["lr"],
               patience=rc["patience"], name=f"gru-{gru.loss_name}", log=log)
    timings["gru_train_s"] = time.time() - t0
    gru_mean = gru  # network giving the expected prediction E[y | x]
    if use_median:
        gru_mean = GRURegressor(n_f, n_h, hidden=rc["hidden"], loss="mse").to(device)
        t0 = time.time()
        fit_neural(gru_mean, tr_b, va_b, epochs=rc["epochs"], batch_size=rc["batch_size"],
                   lr=rc["lr"], patience=rc["patience"], name="gru-mse", log=log)
        timings["gru_mse_train_s"] = time.time() - t0
        torch.save(gru_mean.state_dict(), out / "gru_mse.pt")
    gbn = GRUGBN(n_f, n_h, hidden=rc["hidden"], min_std=rc["min_std"]).to(device)
    t0 = time.time()
    fit_neural(gbn, tr_b, va_b, epochs=rc["epochs"], batch_size=rc["batch_size"], lr=rc["lr"],
               patience=rc["patience"], name="gru-gbn", log=log)
    timings["gbn_train_s"] = time.time() - t0
    torch.save(gru.state_dict(), out / "gru.pt")
    torch.save(gbn.state_dict(), out / "gru_gbn.pt")
    gru.eval()
    gru_mean.eval()
    gbn.eval()
    with torch.no_grad():  # residual scale for the point forecaster's predictive density
        res = np.concatenate([(gru(w) - y).cpu().numpy() for w, y in va_b.batches(8192, shuffle=False)])
    gru_scale = np.abs(res).mean(0) if use_median else np.sqrt((res ** 2).mean(0))

    # ------------------------------------------------------- prediction wrappers
    def neural_predict(x_stream, x_cur, mask_stream, model_kind, idx):
        offs = torch.arange(-w_rnn + 1, 1, device=device)
        means, variances, lps = [], [], []
        x_dev = torch.as_tensor(x_stream, dtype=torch.float32, device=device)
        for s in range(0, len(idx), 8192):
            t = torch.as_tensor(idx[s:s + 8192], device=device)
            win = x_dev[t[:, None] + offs]
            with torch.no_grad():
                if model_kind in ("gru", "gru_mean"):
                    net = gru if model_kind == "gru" else gru_mean
                    means.append(net(win).cpu().numpy())
                else:
                    cur = torch.as_tensor(x_cur[idx[s:s + 8192]], device=device)
                    miss = torch.as_tensor(mask_stream[idx[s:s + 8192]], device=device)
                    m, v, lp = gbn.predict(win[:, :-1], cur, miss)
                    means.append(m.cpu().numpy())
                    variances.append(v.cpu().numpy())
                    lps.append(lp.cpu().numpy())
        if model_kind in ("gru", "gru_mean"):
            return np.concatenate(means), None, None
        return np.concatenate(means), np.concatenate(variances), np.concatenate(lps)

    def predict_pc(x_cur, mask, idx, y):
        xw, mw = _flat(x_cur, idx, w_pc), _flat(mask, idx, w_pc)
        t0 = time.time()
        m, _, lpx, med = pc.predict(xw, mw)
        lat = (time.time() - t0) / len(xw) * 1e6
        nll = -pc.interval_log_prob(xw, mw, y, delta).mean()
        return {"point": med if use_median else m, "mean": m, "nll": nll,
                "logp": lpx, "n_obs": (~mw).sum(1), "latency_us": lat}

    def predict_gnb(x_imp, idx, y):
        xg = _flat(x_imp, idx, w_pc)
        m, _, lpx, med = gnb.predict(xg)
        return {"point": med if use_median else m, "mean": m,
                "nll": -gnb.interval_log_prob(xg, y, delta).mean(),
                "logp": lpx, "n_obs": np.full(len(xg), xg.shape[1])}

    def predict_gru(x_imp, idx, y):
        m, _, _ = neural_predict(x_imp, None, None, "gru", idx)
        mean = m if gru_mean is gru else neural_predict(x_imp, None, None, "gru_mean", idx)[0]
        if use_median:  # Laplace predictive with the validation residual scale
            nll = -laplace_interval_logprob(y, m, gru_scale, delta).mean()
        else:
            nll = -gaussian_interval_logprob(y, m, gru_scale, delta).mean()
        return {"point": m, "mean": mean, "nll": nll}

    def predict_gbn(x_imp, x_cur, mask, idx, y):
        m, v, lpx = neural_predict(x_imp, x_cur, mask, "gbn", idx)
        nll = -gaussian_interval_logprob(y, m, np.sqrt(v), delta).mean()
        return {"point": m, "mean": m, "nll": nll, "logp": lpx,
                "n_obs": (~mask[idx]).sum(1)}

    y_train_std = y_tr[i_tr_pc]

    def unconditional(y):
        """Constant forecasts and the empirical training distribution of the targets."""
        zero = np.zeros_like(y)
        median = np.broadcast_to(ts.transform(np.nanmedian(train.y, 0)[None]), zero.shape)
        lp = np.stack([empirical_interval_logprob(y_train_std[:, k], y[:, k], delta[k])
                       for k in range(n_h)], 1)
        return {"point": median if use_median else zero, "mean": zero, "nll": -lp.mean()}

    # -------------------------------------------- clean validation (model selection)
    yv_std = y_va[i_va]
    no_miss = np.zeros_like(x_va, dtype=bool)
    val_score = Scorer(ts, val.y[i_va], eps_max)
    val_preds = {
        "unconditional": unconditional(yv_std),
        "pc": predict_pc(x_va, no_miss, i_va, yv_std),
        "gnb": predict_gnb(x_va, i_va, yv_std),
        "gru": predict_gru(x_va, i_va, yv_std),
        "gru_gbn": predict_gbn(x_va, x_va, no_miss, i_va, yv_std),
    }
    val_metrics = {}
    for k, p in val_preds.items():
        sc = val_score(p)
        val_metrics[k] = {m: sc[m] for m in ("mae_x1e4", "mrec_auc", "rmse_x1e4", "nll_y")}
        log(f"[val] {k:>13s}  MAE={sc['mae_x1e4']:.4f}  MREC={sc['mrec_auc']:.4f}  "
            f"RMSE={sc['rmse_x1e4']:.4f}  NLL={sc['nll_y']:.4f}")

    # ------------------------------------------------------------ evaluation
    rows: list[dict] = []
    y_eval = y_te[i_te]
    score = Scorer(ts, test.y[i_te], eps_max)
    reference = score(unconditional(y_eval))  # uses no features, so identical in every regime
    for regime in parse_regimes(cfg["regimes"]):
        mseed = seed * 100_003 + zlib.crc32(regime.name.encode())
        raw_mask = make_mask(regime, len(test), N_LOB, mseed, cfg["burst"]["mean_length"],
                             cfg["burst"]["group"])
        x_cur = fs.transform(masked_features(test.lob, test.seg, raw_mask, cfg["features"]))
        mask = np.isnan(x_cur)  # unknown inputs, including features derived from missing entries
        rate, feat_rate = float(raw_mask[i_te].mean()), float(mask[i_te].mean())
        meta = {"regime": regime.name, "masking": regime.label, "missing_rate": rate,
                "feature_missing_rate": feat_rate}

        rows.append({"model": "Unconditional (training) predictor", "strategy": "-", **meta,
                     **reference})
        p = predict_pc(x_cur, mask, i_te, y_eval)
        rows.append({"model": "Static PC", "strategy": "Exact marginalisation", **meta, **score(p),
                     "latency_us": p["latency_us"]})
        for strategy in cfg["strategies"]:
            x_imp = impute(x_cur, mask, test.seg, strategy)
            sname = {"mean": "Mean imputation", "ffill": "Forward-fill"}[strategy]
            rows.append({"model": "Gaussian Naive Bayes", "strategy": sname, **meta,
                         **score(predict_gnb(x_imp, i_te, y_eval))})
            rows.append({"model": "Standard GRU", "strategy": sname, **meta,
                         **score(predict_gru(x_imp, i_te, y_eval))})
            rows.append({"model": "GRU-GBN", "strategy": f"{sname} (history) + exact GBN (current)",
                         **meta, **score(predict_gbn(x_imp, x_cur, mask, i_te, y_eval))})
        last = [r for r in rows if r["regime"] == regime.name]
        log(f"[eval] {regime.name:>9s} missing={rate:.3f} inputs={feat_rate:.3f} | "
            + " | ".join(f"{r['model'][:10]}/{r['strategy'][:4]} mae={r['mae_x1e4']:.3f}" for r in last))

    meta = {"timings_s": timings, "pc_parameters": n_params, "eval_samples": int(len(i_te)),
            "target_stats": target_stats, "validation": val_metrics,
            "rec_eps_max": eps_max.tolist(), "pc_history": pc.history}
    (out / "summary.json").write_text(json.dumps(meta, indent=2))
    write_reports(rows, out)
    log(f"done. results in {out}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the baseline experiment.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="runs/baseline")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config entries, e.g. pc.num_units=64 rnn.epochs=2")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg["data_dir"], cfg["out_dir"] = args.data_dir, args.out
    for item in args.set:
        key, val = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = yaml.safe_load(val)
    run(cfg)


if __name__ == "__main__":
    main()
