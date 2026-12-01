"""Stretch milestone runner: online structure learning, joint MAP completion, GPU scaling.

Usage:
    python -m lobpc.stretch online     --config configs/stretch.yaml --data-dir data/raw --out runs/online
    python -m lobpc.stretch completion --config configs/stretch.yaml --data-dir data/raw --out runs/completion
    python -m lobpc.stretch scaling    --config configs/stretch.yaml --data-dir data/raw --out runs/scaling

Each study writes ``<study>.json`` (every number) and ``<study>.md`` (tables) to ``--out``.
See ``online.py``, ``completion.py`` and ``engine.py`` for the methods.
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

from .data import HORIZONS, N_LOB, FeatureScaler, build_stream, load_splits, make_features, masked_features
from .masking import make_mask, parse_regimes
from .medium import Logger
from .models.deep import Batcher
from .models.dspn import TemplateDSPN, check_template_invariance, check_unrolled, learn_structure, template_graph

DEFAULTS: dict = {
    "seed": 0,
    "device": "auto",
    "val_fraction": 0.1,
    "burst": {"mean_length": 10, "group": "level"},
    "dspn": {"k_grid": [8, 16, 32], "n_comp": 2, "search_iters": 2, "std_min": 0.05, "std_max": 3.0,
             "train_windows": 20000, "val_windows": 3000, "epochs": 8, "search_epochs": 2,
             "batch_size": 256, "lr": 0.01, "patience": 2},
    "online": {"window": 50, "chunk": 20, "regimes": ["clean", "random-30", "burst-30"],
               "etas": [0.01, 0.05, 0.2], "prior": 0.01, "init_windows": 100,
               "structure": {"k_min": 4, "k_max": 64, "edit_every": 10, "buffer_chunks": 8,
                             "refine_iters": 3, "prune_flow": 0.002,
                             "ph": {"delta": 0.005, "threshold": 0.5, "burn_in": 5}},
               "refit": {"every": 10, "buffer_chunks": 8, "iters": 10},
               "after_switch": 3, "max_chunks": None},
    "completion": {"window": 65, "regimes": ["burst-30", "burst-50", "burst-70", "random-50"],
                   "train_stride": 8, "max_test_windows": 3000, "max_val_windows": 600,
                   "lambdas": [0.0, 0.25, 1.0, 4.0], "select_regime": "burst-50",
                   "steps": 150, "lr": 0.05, "batch_size": 512,
                   "stft": {"tw": 8, "stride": 4, "sigma": 0.4},
                   "wein": {"k": 8, "depth": 4, "n_reps": 8, "epochs": 20, "batch_size": 512,
                            "step": 0.05, "patience": 3, "min_var": 1e-2, "max_var": 25.0}},
    "scaling": {"levels": [10, 20, 50], "dspn_k": 32, "dspn_window": 100, "dspn_batch": 1024,
                "dspn_elems": 2.0e8,
                "wein_window": 32, "wein_hop": 8, "wein_batch": 256,
                "wein": {"k": 8, "depth": 5, "n_reps": 8}, "stream_batch": 4096,
                "reps": 20, "warmup": 5, "try_compile": True, "missing_rate": 0.3,
                "stft": {"tw": 8, "stride": 4, "sigma": 0.4}},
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


def _device(cfg) -> torch.device:
    if cfg["device"] == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg["device"])


def _tiled_windows(x: np.ndarray, starts: np.ndarray, window: int) -> torch.Tensor:
    return torch.as_tensor(x[starts[:, None] + np.arange(window)[None]], dtype=torch.float32)


def train_dspn(x_train: np.ndarray, seg_train: np.ndarray, x_val: np.ndarray, seg_val: np.ndarray,
               window: int, dc: dict, dev, seed: int, log) -> tuple[TemplateDSPN, dict]:
    """Generative DSPN: Algorithm 1 (grow K) and Algorithms 2-3 (local search), as in the medium run."""
    rng = np.random.default_rng(seed)
    n_feat = x_train.shape[1]

    def valid(seg):
        t = np.arange(window - 1, len(seg))
        return t[seg[t - window + 1] == seg[t]]

    tr_idx = valid(seg_train)
    va_idx = valid(seg_val)
    dummy_tr = np.zeros((len(x_train), 1), dtype=np.int64)
    dummy_va = np.zeros((len(x_val), 1), dtype=np.int64)
    tr = Batcher(x_train, dummy_tr, tr_idx, window, dev, torch.long, dc["train_windows"], seed)
    va = Batcher(x_val, dummy_va, va_idx, window, dev, torch.long, dc["val_windows"], seed)

    def make(k):
        m = TemplateDSPN(n_feat, k, dc["n_comp"], n_horizons=0, std_min=dc["std_min"],
                         std_max=dc["std_max"], seed=seed).to(dev)
        m.init_from_data(x_train[~np.isnan(x_train).any(1)], seed)
        return m

    corr = np.corrcoef(x_train[rng.choice(len(x_train), min(50000, len(x_train)), replace=False)].T)
    fit_kw = {"epochs": dc["epochs"], "batch_size": dc["batch_size"], "lr": dc["lr"], "patience": dc["patience"]}
    search_kw = dict(fit_kw, epochs=dc["search_epochs"], patience=1)
    t0 = time.time()
    model, trace = learn_structure(make, tr, va, corr, k_grid=dc["k_grid"], search_iters=dc["search_iters"],
                                   fit_kw=fit_kw, search_fit_kw=search_kw, seed=seed, log=log)
    model.eval()
    trace["seconds"] = time.time() - t0
    trace["k"] = model.n_states
    trace["invariance"] = check_template_invariance(*template_graph(model))
    trace["unrolled_valid"] = bool(check_unrolled(model, 3))
    return model, trace


# ===================================================================== online
def run_online(cfg: dict) -> dict:
    from .online import OnlineEM, OnlineStructure, WindowedRefit, chunk_conditions, tile_windows

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "log.txt")
    seed, dev = int(cfg["seed"]), _device(cfg)
    torch.manual_seed(seed)
    oc = cfg["online"]
    w, chunk = int(oc["window"]), int(oc["chunk"])
    log(f"[online] device={dev} torch={torch.__version__} config={json.dumps(cfg)}")
    t_start = time.time()
    train, val, test = load_splits(cfg["data_dir"], cfg["val_fraction"], HORIZONS)
    f_train = make_features(train.lob, train.seg)
    scaler = FeatureScaler().fit(f_train)
    x_train = scaler.transform(f_train)
    x_val = scaler.transform(make_features(val.lob, val.seg))
    model, trace = train_dspn(x_train, train.seg, x_val, val.seg, w, cfg["dspn"], dev, seed, log)
    summary: dict = {"config": cfg, "static": trace}
    corr = np.corrcoef(x_train[np.random.default_rng(seed).choice(len(x_train), 50000)].T)

    val_starts = tile_windows(val.seg, w)
    val_win = _tiled_windows(x_val, val_starts, w)
    init_win = val_win[: int(oc["init_windows"])].to(dev)

    def prequential(learner, windows: torch.Tensor, structure: bool = False) -> dict:
        n_chunks = len(windows) // chunk
        if oc.get("max_chunks"):
            n_chunks = min(n_chunks, int(oc["max_chunks"]))
        ll, ll_obs, secs, ks, alarms = [], [], [], [], []
        for q in range(n_chunks):
            wq = windows[q * chunk:(q + 1) * chunk].to(dev)
            mdl = learner.model if learner is not None else model
            with torch.no_grad():
                lp = mdl.log_prob(wq, torch.isnan(wq))
            n_obs = float((~torch.isnan(wq)).sum())
            ll.append(float(lp.mean()) / w)
            ll_obs.append(float(lp.sum()) / max(n_obs, 1.0))
            ks.append(mdl.n_states)
            if learner is None:
                continue
            t0 = time.time()
            if structure:
                alarm = learner.observe_score(ll[-1])
                alarms.append(bool(alarm))
                learner.update(wq, alarm=alarm)
            else:
                learner.update(wq)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            secs.append(time.time() - t0)
        res = {"ll_per_tick": ll, "ll_per_obs": ll_obs, "k": ks, "update_seconds": secs}
        if structure:
            res["alarms"] = alarms
        return res

    # eta chosen on the validation stream (clean), as a learner would be tuned before deployment
    eta_val = {}
    for eta in oc["etas"]:
        r = prequential(OnlineEM(model, init_win, eta, oc["prior"]), val_win[len(init_win):])
        eta_val[str(eta)] = float(np.mean(r["ll_per_tick"]))
        log(f"[online] validation: eta={eta} prequential log p/tick {eta_val[str(eta)]:.4f}")
    eta = float(max(eta_val, key=eta_val.get))
    summary["eta_validation"], summary["eta"] = eta_val, eta
    static_val = prequential(None, val_win[len(init_win):])
    summary["static_validation_ll_per_tick"] = float(np.mean(static_val["ll_per_tick"]))

    # market conditions of each test chunk, thresholds from training chunks
    tr_starts = tile_windows(train.seg, w)
    _, ref = chunk_conditions(train.lob, train.seg, tr_starts, w, chunk)
    te_starts = tile_windows(test.seg, w)
    conds, _ = chunk_conditions(test.lob, test.seg, te_starts, w, chunk, ref, oc["after_switch"])
    summary["condition_thresholds"] = ref
    summary["conditions"] = conds
    summary["n_test_windows"], summary["n_chunks"] = int(len(te_starts)), int(len(te_starts) // chunk)

    sc = oc["structure"]
    results = {}
    for reg in parse_regimes(oc["regimes"]):
        t0 = time.time()
        rseed = seed * 1000 + zlib.crc32(reg.name.encode()) % 1000
        mask = make_mask(reg, len(test), N_LOB, rseed, cfg["burst"]["mean_length"], cfg["burst"]["group"])
        xm = scaler.transform(masked_features(test.lob, test.seg, mask))
        win = _tiled_windows(xm, te_starts, w)
        learners = {
            "static": (None, False),
            f"online EM (eta={eta:g})": (OnlineEM(model, init_win, eta, oc["prior"]), False),
            "online structure": (OnlineStructure(model, init_win, eta=eta, prior=oc["prior"],
                                                 k_min=sc["k_min"], k_max=sc["k_max"],
                                                 edit_every=sc["edit_every"], buffer_chunks=sc["buffer_chunks"],
                                                 refine_iters=sc["refine_iters"], prune_flow=sc["prune_flow"],
                                                 corr=corr, ph=sc["ph"], seed=seed), True),
            "windowed refit": (WindowedRefit(model, oc["refit"]["every"], oc["refit"]["buffer_chunks"],
                                             oc["refit"]["iters"], oc["prior"]), False),
        }
        if reg.kind == "clean":  # step-size sensitivity, clean stream only
            for e2 in oc["etas"]:
                if float(e2) != eta:
                    learners[f"online EM (eta={float(e2):g})"] = (OnlineEM(model, init_win, float(e2), oc["prior"]), False)
        res = {}
        for name, (learner, structure) in learners.items():
            t1 = time.time()
            res[name] = prequential(learner, win, structure=structure)
            if isinstance(learner, OnlineStructure):
                res[name]["edits"] = learner.log
                res[name]["final_valid"] = bool(all(check_template_invariance(*template_graph(learner.model)).values())
                                                and check_unrolled(learner.model, 3))
            if isinstance(learner, WindowedRefit):
                res[name]["refit_seconds"] = learner.seconds
            log(f"[online] {reg.name} {name}: log p/tick {np.mean(res[name]['ll_per_tick']):.4f} "
                f"({time.time() - t1:.0f}s)")
        results[reg.name] = res
        log(f"[online] regime {reg.name} done in {time.time() - t0:.0f}s")
    summary["results"] = results
    summary["seconds"] = time.time() - t_start
    (out / "online.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    write_online_report(out / "online.md", summary)
    log(f"[online] done in {summary['seconds'] / 60:.1f} min")
    return summary


def write_online_report(path: Path, s: dict) -> None:
    from .online import mean_se

    conds = [c["condition"] for c in s["conditions"]]
    lines = ["# Online adaptation of the DSPN (prequential, test days 8-10)", "",
             f"Offline DSPN: K = {s['static']['k']} interface nodes, trained on days 1-7. "
             f"{s['n_test_windows']} non-overlapping test windows of {s['config']['online']['window']} "
             f"snapshots in {s['n_chunks']} chunks of {s['config']['online']['chunk']}; each chunk is "
             "scored before the learner updates on it.", "",
             f"Online-EM step size eta = {s['eta']:g}, chosen on the validation stream "
             f"(prequential log p/tick: {', '.join(f'{k}: {v:.4f}' for k, v in s['eta_validation'].items())}; "
             f"static {s['static_validation_ll_per_tick']:.4f}).", ""]
    for reg, res in s["results"].items():
        lines += [f"## {reg}", "",
                  "| Learner | log p(x_O) / tick | gain over static (± se) | median gain | "
                  "log p / observed entry | mean update (ms) | final K |",
                  "| :-- | --: | --: | --: | --: | --: | --: |"]
        base = np.asarray(res["static"]["ll_per_tick"])
        for name, r in res.items():
            ll = np.asarray(r["ll_per_tick"])
            g, se = mean_se(ll - base[:len(ll)])
            upd = f"{1e3 * np.mean(r['update_seconds']):.1f}" if r["update_seconds"] else "-"
            gain = "-" if name == "static" else f"{g:+.3f} ± {se:.3f}"
            med = "-" if name == "static" else f"{np.median(ll - base[:len(ll)]):+.3f}"
            lines.append(f"| {name} | {ll.mean():.4f} | {gain} | {med} | {np.mean(r['ll_per_obs']):.4f} | "
                         f"{upd} | {r['k'][-1]} |")
        lines += ["", "Gain over static by market condition (mean ± se over chunks):", "",
                  "| Learner | " + " | ".join(f"{c} (n={conds.count(c)})" for c in sorted(set(conds))) + " |",
                  "| :-- |" + " --: |" * len(set(conds))]
        for name, r in res.items():
            if name == "static":
                continue
            ll = np.asarray(r["ll_per_tick"])
            cells = []
            for c in sorted(set(conds)):
                sel = [i for i, cc in enumerate(conds[:len(ll)]) if cc == c]
                g, se = mean_se(ll[sel] - base[sel]) if sel else (float("nan"), float("nan"))
                cells.append(f"{g:+.3f} ± {se:.3f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        st = res.get("online structure", {})
        if st.get("edits") is not None:
            acc = [e for e in st["edits"] if e["accepted"] != "keep"]
            lines += ["", f"Structure: {len(st['edits'])} edit rounds "
                          f"({sum(e['reason'] == 'drift' for e in st['edits'])} triggered by drift alarms), "
                          f"{len(acc)} edits accepted, K {st['k'][0]} -> {st['k'][-1]}; template valid after "
                          f"all edits: {st.get('final_valid')}. Accepted: "
                          + ("; ".join(f"chunk {e['chunk']}: {e['accepted']}" for e in acc[:12]) or "none")
                          + ("; ..." if len(acc) > 12 else "") + "."]
        rf = res.get("windowed refit", {})
        if rf.get("refit_seconds"):
            lines += [f"Windowed refit: {len(rf['refit_seconds'])} refits, "
                      f"{np.mean(rf['refit_seconds']):.2f} s each on average."]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ================================================================= completion
def run_completion(cfg: dict) -> dict:
    from .completion import (AnchoredBook, SpectralPrior, completion_errors, ffill_window, joint_refine,
                             last_known_mid, linear_interp, local_map, mean_fill, valid_starts)
    from .stft import STFT

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "log.txt")
    seed, dev = int(cfg["seed"]), _device(cfg)
    torch.manual_seed(seed)
    cc = cfg["completion"]
    w = int(cc["window"])
    log(f"[completion] device={dev} torch={torch.__version__} config={json.dumps(cfg)}")
    t_start = time.time()
    train, val, test = load_splits(cfg["data_dir"], cfg["val_fraction"], HORIZONS)
    rng = np.random.default_rng(seed)
    ok_tr = ~np.isnan(last_known_mid(train.lob, train.seg, None))
    tr_starts = valid_starts(train.seg, w, ok_tr, int(cc["train_stride"]))
    book = AnchoredBook(w).fit(train.lob, train.seg, tr_starts)
    z_tr, _, _ = book.windows(train.lob, train.seg, tr_starts)
    va_starts = valid_starts(val.seg, w, ~np.isnan(last_known_mid(val.lob, val.seg, None)), w)
    z_va, _, _ = book.windows(val.lob, val.seg, va_starts)

    # DSPN over the anchored book: trained on windows of the completion length
    dc = cfg["dspn"]
    n_feat = N_LOB
    dummy = np.zeros((len(z_tr) * w, 1), dtype=np.int64)
    flat_tr = z_tr.reshape(-1, n_feat)
    idx_tr = np.arange(w - 1, len(flat_tr), w)  # window ends of the stacked training windows
    flat_va = z_va.reshape(-1, n_feat)
    idx_va = np.arange(w - 1, len(flat_va), w)
    tr_b = Batcher(flat_tr, dummy, idx_tr, w, dev, torch.long, dc["train_windows"], seed)
    va_b = Batcher(flat_va, np.zeros((len(flat_va), 1), dtype=np.int64), idx_va, w, dev, torch.long,
                   dc["val_windows"], seed)

    def make(k):
        m = TemplateDSPN(n_feat, k, dc["n_comp"], n_horizons=0, std_min=dc["std_min"],
                         std_max=dc["std_max"], seed=seed).to(dev)
        m.init_from_data(flat_tr, seed)
        return m

    corr = np.corrcoef(flat_tr[rng.choice(len(flat_tr), min(50000, len(flat_tr)), replace=False)].T)
    fit_kw = {"epochs": dc["epochs"], "batch_size": dc["batch_size"], "lr": dc["lr"], "patience": dc["patience"]}
    t0 = time.time()
    dspn, trace = learn_structure(make, tr_b, va_b, corr, k_grid=dc["k_grid"], search_iters=dc["search_iters"],
                                  fit_kw=fit_kw, search_fit_kw=dict(fit_kw, epochs=dc["search_epochs"], patience=1),
                                  seed=seed, log=log)
    dspn.eval()
    trace.update({"seconds": time.time() - t0, "k": dspn.n_states,
                  "invariance": check_template_invariance(*template_graph(dspn)),
                  "unrolled_valid": bool(check_unrolled(dspn, 3))})
    summary: dict = {"config": cfg, "dspn": trace}

    stft = STFT(**cc["stft"])
    prior = SpectralPrior(book, stft, cc["wein"], seed)
    zt = torch.as_tensor(z_tr[rng.choice(len(z_tr), min(len(z_tr), dc["train_windows"]), replace=False)],
                         device=dev)
    prior.fit(zt, torch.as_tensor(z_va, device=dev), log=log)
    summary["wein"] = {"history": prior.wein.history, "n_vars": prior.wein.n_vars,
                       "r_std_bps": prior.r_std_}

    bs = int(cc["batch_size"])

    def run_methods(clean, obs, m, lams, lam_li=None) -> dict:
        x = torch.as_tensor(obs, device=dev)
        res = {"mean imputation": mean_fill(obs), "forward fill": ffill_window(obs),
               "linear interpolation": linear_interp(obs)}
        with torch.no_grad():
            res["DSPN smoothed conditional mean"] = torch.cat(
                [dspn.posterior_mean(x[s:s + bs], torch.isnan(x[s:s + bs])) for s in range(0, len(x), bs)]).cpu().numpy()
            p1 = torch.cat([local_map(dspn, x[s:s + bs]) for s in range(0, len(x), bs)])
        res["two-phase: phase 1 (local MAP)"] = p1.cpu().numpy()
        for lam in lams:
            name = ("two-phase: phase 1 + 2 (DSPN)" if lam == 0
                    else f"two-phase: phase 1 + 2 (DSPN + WEin, lambda={lam:g})")
            z = torch.cat([joint_refine(dspn, x[s:s + bs], p1[s:s + bs], prior, lam, cc["steps"], cc["lr"])
                           for s in range(0, len(x), bs)])
            res[name] = z.cpu().numpy()
        if lam_li is not None:  # does joint refinement improve on a strong heuristic start?
            li = torch.as_tensor(res["linear interpolation"], device=dev)
            z = torch.cat([joint_refine(dspn, x[s:s + bs], li[s:s + bs], prior, lam_li, cc["steps"], cc["lr"])
                           for s in range(0, len(x), bs)])
            res[f"phase 2 from linear interpolation (lambda={lam_li:g})"] = z.cpu().numpy()
        return res

    def overall_rmse(pred, clean, m):
        return float(np.sqrt(np.mean((pred - clean)[m] ** 2)))

    # lambda on validation windows under the selection regime
    sel = parse_regimes([cc["select_regime"]])[0]
    vmask = make_mask(sel, len(val), N_LOB, seed + 11, cfg["burst"]["mean_length"], cfg["burst"]["group"])
    vs = va_starts[: int(cc["max_val_windows"])]
    vs = vs[~np.isnan(last_known_mid(val.lob, val.seg, vmask)[vs])]
    v_clean, v_obs, v_m = book.windows(val.lob, val.seg, vs, vmask)
    vres = run_methods(v_clean, v_obs, v_m, cc["lambdas"])
    lam_scores = {}
    for lam in cc["lambdas"]:
        key = ("two-phase: phase 1 + 2 (DSPN)" if lam == 0
               else f"two-phase: phase 1 + 2 (DSPN + WEin, lambda={lam:g})")
        lam_scores[str(lam)] = overall_rmse(vres[key], v_clean, v_m)
    lam_best = float(min(lam_scores, key=lam_scores.get))
    summary["lambda_validation_rmse"], summary["lambda"] = lam_scores, lam_best
    log(f"[completion] validation RMSE by lambda {lam_scores}; chosen {lam_best:g}")
    lams = sorted({0.0, lam_best} | ({1.0} if lam_best == 0 else set()))

    rows = []
    for reg in parse_regimes(cc["regimes"]):
        t0 = time.time()
        rseed = seed * 1000 + zlib.crc32(("completion-" + reg.name).encode()) % 1000
        mask = make_mask(reg, len(test), N_LOB, rseed, cfg["burst"]["mean_length"], cfg["burst"]["group"])
        km = ~np.isnan(last_known_mid(test.lob, test.seg, mask))
        st = valid_starts(test.seg, w, km, w)
        if len(st) > cc["max_test_windows"]:
            st = np.sort(rng.choice(st, int(cc["max_test_windows"]), replace=False))
        clean, obs, m = book.windows(test.lob, test.seg, st, mask)
        res = run_methods(clean, obs, m, lams, lam_li=lam_best)
        with torch.no_grad():
            for name, pred in res.items():
                zt_ = torch.as_tensor(pred, device=dev)
                lp = torch.cat([dspn.log_prob(zt_[s:s + bs], torch.zeros_like(zt_[s:s + bs], dtype=torch.bool))
                                for s in range(0, len(zt_), bs)])
                r = {"regime": reg.name, "method": name, "missing_rate": float(m.mean()),
                     "n_windows": int(len(st)), "dspn_logp_per_tick": float(lp.mean()) / w,
                     "rmse_std": overall_rmse(pred, clean, m)}
                r.update(completion_errors(pred, clean, m, book))
                rows.append(r)
        log(f"[completion] {reg.name}: {len(st)} windows, {time.time() - t0:.0f}s; "
            + ", ".join(f"{r['method'][:28]} mid {r['mid_rmse']:.2f}" for r in rows if r["regime"] == reg.name))
    summary["rows"] = rows
    summary["seconds"] = time.time() - t_start
    (out / "completion.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    write_completion_report(out / "completion.md", summary)
    log(f"[completion] done in {summary['seconds'] / 60:.1f} min")
    return summary


def write_completion_report(path: Path, s: dict) -> None:
    cc = s["config"]["completion"]
    lines = ["# Joint MAP completion of missing ticks (test days 8-10)", "",
             f"Windows of {cc['window']} snapshots; anchored 10-level book (40 variables per slice). "
             f"DSPN with K = {s['dspn']['k']}; WEin over the STFT of the mid-price returns "
             f"({s['wein']['n_vars']} complex coefficients). lambda = {s['lambda']:g} chosen on validation "
             f"windows under {cc['select_regime']} (overall RMSE in standardised units: "
             + ", ".join(f"{k}: {v:.4f}" for k, v in s["lambda_validation_rmse"].items()) + ").", "",
             "Errors on masked entries only. Prices and mid in basis points from the anchor; volumes in "
             "log1p(v / median) units. Best value per regime in bold.", ""]
    regs = list(dict.fromkeys(r["regime"] for r in s["rows"]))
    cols = [("price_rmse", "price RMSE"), ("price_mae", "price MAE"), ("mid_rmse", "mid RMSE"),
            ("mid_mae", "mid MAE"), ("volume_rmse", "volume RMSE"), ("volume_mae", "volume MAE"),
            ("dspn_logp_per_tick", "log p_DSPN / tick")]
    for reg in regs:
        rr = [r for r in s["rows"] if r["regime"] == reg]
        lines += [f"## {reg} (missing {100 * rr[0]['missing_rate']:.1f}% of entries, {rr[0]['n_windows']} windows)", "",
                  "| Method | " + " | ".join(c[1] for c in cols) + " |",
                  "| :-- |" + " --: |" * len(cols)]
        best = {}
        for key, _ in cols:
            vals = [r[key] for r in rr if np.isfinite(r[key])]
            best[key] = (max(vals) if key == "dspn_logp_per_tick" else min(vals)) if vals else None
        for r in rr:
            cells = []
            for key, _ in cols:
                v = f"{r[key]:.3f}"
                cells.append(f"**{v}**" if best[key] is not None and abs(r[key] - best[key]) < 1e-12 else v)
            lines.append(f"| {r['method']} | " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# =================================================================== scaling
def run_scaling(cfg: dict) -> dict:
    from .data import TEST_FILES
    from .engine import (DSPNStreams, DSPNWindows, WEinSpectra, benchmark_workload, deepen_book, make_wein,
                         peak_memory_gb, relative_features, reset_peak)
    from .stft import STFT

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "log.txt")
    seed, dev = int(cfg["seed"]), _device(cfg)
    torch.manual_seed(seed)
    sc = cfg["scaling"]
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    log(f"[scaling] device={dev} ({gpu}) torch={torch.__version__} config={json.dumps(cfg)}")
    stream = build_stream([Path(cfg["data_dir"]) / TEST_FILES[0]], HORIZONS)
    rng = np.random.default_rng(seed)
    stft = STFT(**sc["stft"])
    rows = []
    for levels in sc["levels"]:
        book = deepen_book(stream.lob, levels, seed)
        x = relative_features(book)
        f = x.shape[1]
        common = {"levels": levels, "features": f}
        # DSPN windows under random dropout
        t = int(sc["dspn_window"])
        # the slice networks materialise (B T, K, C, F) leaf values: cap B by an element budget
        b = int(max(8, min(sc["dspn_batch"], sc["dspn_elems"] // (t * sc["dspn_k"] * 2 * f))))
        st = rng.integers(0, len(x) - t, b)
        xw = torch.as_tensor(x[st[:, None] + np.arange(t)[None]], device=dev)
        miss = torch.rand(xw.shape, device=dev) < sc["missing_rate"]
        xw = torch.where(miss, torch.full_like(xw, float("nan")), xw)
        dspn = TemplateDSPN(f, int(sc["dspn_k"]), 2, n_horizons=0, seed=seed).to(dev)
        dspn.init_from_data(x, seed)
        reset_peak(dev)
        try:
            r = benchmark_workload(f"DSPN windows L={levels}", DSPNWindows(dspn), (xw, miss), xw.numel() * 4,
                                   dev=dev, reps=sc["reps"], warmup=sc["warmup"], try_compile=sc["try_compile"],
                                   log=log)
            r.update(common, kind="DSPN windows", batch=b, window=t, k=dspn.n_states,
                     circuit_edges=dspn.circuit_size(t), peak_mem_gb=peak_memory_gb(dev),
                     windows_per_s=b / r[r["best_mode"]]["seconds"])
        except torch.cuda.OutOfMemoryError as exc:
            r = dict(common, kind="DSPN windows", error=f"OOM at batch {b}: {str(exc)[:100]}")
        rows.append(r)
        del xw, miss
        # streaming per-tick update for many instruments
        bs = int(sc["stream_batch"])
        xt = torch.as_tensor(x[rng.integers(0, len(x), bs)], device=dev)
        mt = torch.rand(xt.shape, device=dev) < sc["missing_rate"]
        post = torch.log_softmax(torch.randn(bs, dspn.n_states, device=dev), -1)
        reset_peak(dev)
        try:
            r = benchmark_workload(f"DSPN streams L={levels}", DSPNStreams(dspn), (post, xt, mt), xt.numel() * 4,
                                   dev=dev, reps=sc["reps"], warmup=sc["warmup"], try_compile=sc["try_compile"],
                                   log=log)
            r.update(common, kind="DSPN streaming", batch=bs, k=dspn.n_states, peak_mem_gb=peak_memory_gb(dev),
                     ticks_per_s=bs / r[r["best_mode"]]["seconds"])
        except torch.cuda.OutOfMemoryError as exc:
            r = dict(common, kind="DSPN streaming", error=f"OOM at batch {bs}: {str(exc)[:100]}")
        rows.append(r)
        # WEin over the STFT of every channel
        tw, hop = int(sc["wein_window"]), int(sc["wein_hop"])
        bw = int(sc["wein_batch"])
        st = rng.integers(0, len(x) - tw, bw)
        xs = torch.as_tensor(x[st[:, None] + np.arange(tw)[None]], device=dev)
        wcfg = dict(sc["wein"])
        nf = (tw - stft.tw) // stft.stride + 1
        n_vars = f * nf * stft.n_bins
        wcfg["depth"] = int(min(wcfg["depth"], np.floor(np.log2(n_vars))))
        wein = make_wein(f, tw, stft, wcfg, seed)
        reset_peak(dev)
        try:
            r = benchmark_workload(f"WEin spectra L={levels}", WEinSpectra(wein, stft), (xs,), xs.numel() * 4,
                                   dev=dev, reps=sc["reps"], warmup=sc["warmup"], try_compile=sc["try_compile"],
                                   log=log)
            r.update(common, kind="WEin spectra", batch=bw, window=tw, hop=hop, n_vars=n_vars,
                     depth=wcfg["depth"], circuit_edges=wein.circuit_size(), peak_mem_gb=peak_memory_gb(dev),
                     new_data_gb_per_s=r["best_gb_per_s"] * hop / tw)
        except torch.cuda.OutOfMemoryError as exc:
            r = dict(common, kind="WEin spectra", error=f"OOM: {str(exc)[:120]}")
            log(f"[scaling] WEin L={levels} out of memory")
        rows.append(r)
        del dspn, wein
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    summary = {"config": cfg, "device": gpu, "torch": torch.__version__, "rows": rows}
    (out / "scaling.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    write_scaling_report(out / "scaling.md", summary)
    return summary


def write_scaling_report(path: Path, s: dict) -> None:
    def rate(r, m):
        v = r.get(m, {})
        return f"{v['gb_per_s']:.3f}" if "gb_per_s" in v else ("n/a" if not v else "failed")

    lines = ["# GPU execution engine: throughput on deep books", "",
             f"Device: {s['device']}, torch {s['torch']}. float32 model input in GB/s (10^9 bytes/s); "
             "levels above 10 are synthetic (see `engine.py`). Error: largest relative deviation of the "
             "float32 log-likelihood from a float64 evaluation of the same circuit.", "",
             "| Workload | Levels | Features | Batch | eager | CUDA graph | torch.compile | best GB/s | "
             "max rel. error | peak GPU mem (GB) | notes |",
             "| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | :-- |"]
    for r in s["rows"]:
        if "error" in r and "eager" not in r:
            lines.append(f"| {r['kind']} | {r['levels']} | {r['features']} | - | - | - | - | - | - | - | {r['error']} |")
            continue
        note = ""
        if r["kind"] == "WEin spectra":
            note = (f"{r['n_vars']} coefficients, window {r['window']}, new stream data at hop {r['hop']}: "
                    f"{r['new_data_gb_per_s']:.3f} GB/s")
        elif r["kind"] == "DSPN streaming":
            note = f"{r['ticks_per_s'] / 1e6:.2f} M ticks/s"
        else:
            note = f"T = {r['window']}, K = {r['k']}, 30% missing"
        lines.append(f"| {r['kind']} | {r['levels']} | {r['features']} | {r['batch']} | {rate(r, 'eager')} | "
                     f"{rate(r, 'cuda_graph')} | {rate(r, 'compile')} | {r['best_gb_per_s']:.3f} | "
                     f"{r['max_rel_err_fp32']:.1e} | {r['peak_mem_gb']:.2f} | {note} |")
    comp = [r.get("compile", {}).get("error") for r in s["rows"] if r.get("compile", {}).get("error")]
    if comp:
        lines += ["", f"torch.compile failed on this host: `{comp[0][:160]}`"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ===================================================================== main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=["online", "completion", "scaling"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg["data_dir"], cfg["out_dir"] = args.data_dir, args.out or f"runs/{args.study}"
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.device:
        cfg["device"] = args.device
    {"online": run_online, "completion": run_completion, "scaling": run_scaling}[args.study](cfg)


if __name__ == "__main__":
    main()
