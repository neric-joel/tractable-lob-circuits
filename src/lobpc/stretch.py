"""Stretch milestone runner: online structure learning, joint MAP completion, GPU scaling, and the
label-aware top networks promised in Check-in 2.

Usage:
    python -m lobpc.stretch online     --config configs/stretch.yaml --data-dir data/raw --out runs/online
    python -m lobpc.stretch completion --config configs/stretch.yaml --data-dir data/raw --out runs/completion
    python -m lobpc.stretch scaling    --config configs/stretch.yaml --data-dir data/raw --out runs/scaling
    python -m lobpc.stretch labels     --config configs/stretch.yaml --data-dir data/raw --out runs/labels --seed 0
    python -m lobpc.stretch labels-aggregate runs/labels-s0 runs/labels-s1 runs/labels-s2 --out results/stretch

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
               "etas": [0.01, 0.05, 0.1, 0.2, 0.5], "prior": 0.01, "init_windows": 4000,
               "structure": {"k_min": 4, "k_max": 64, "edit_every": 10, "buffer_chunks": 8,
                             "holdout_chunks": 2, "refine_iters": 3, "rho": 0.5, "margin_se": 2.0,
                             "prune_flow": 0.002,
                             "ph": {"delta": 0.005, "threshold": 0.5, "burn_in": 5}},
               "refit": {"every": 10, "buffer_chunks": 8, "iters": 10},
               "after_switch": 3, "max_chunks": None},
    "completion": {"window": 65, "regimes": ["burst-30", "burst-50", "burst-70", "random-50"],
                   "train_stride": 8, "max_test_windows": 3000, "max_val_windows": 600,
                   "lambdas": [0.0, 0.25, 1.0, 4.0, 16.0, 64.0], "select_regime": "burst-50",
                   "anchor_regime": "burst-50",
                   "steps": 150, "lr": 0.05, "batch_size": 512,
                   "stft": {"tw": 8, "stride": 4, "sigma": 0.4},
                   "wein": {"k": 8, "depth": 4, "n_reps": 8, "epochs": 20, "batch_size": 512,
                            "step": 0.05, "patience": 3, "min_var": 1e-2, "max_var": 25.0}},
    "labels": {"window": 100, "future_margin": 16, "label_horizons": [1, 5, 10], "eval_stride": 4,
               "max_train_windows": 150000, "max_val_windows": 20000,
               "regimes": ["clean", "random-10", "random-20", "random-30", "random-40", "random-50",
                           "burst-10", "burst-20", "burst-30", "burst-40", "burst-50"],
               "structure": {"k_grid": [8, 16, 32, 64], "n_comp": 2, "search_iters": 6, "std_min": 0.05,
                             "std_max": 3.0, "structure_train_windows": 20000, "structure_window": 50,
                             "structure_epochs": 6, "structure_lr": 0.01, "search_epochs": 2, "batch_size": 256},
               "fit": {"epochs": 20, "batch_size": 256, "lr": 0.003, "patience": 4, "gen_weight": 1.0},
               "heads": [{"name": "last slice (medium head)", "kind": "last"},
                         {"name": "path L=2", "kind": "path", "n_slices": 2},
                         {"name": "path L=3", "kind": "path", "n_slices": 3},
                         {"name": "regime R=4", "kind": "regime", "n_regimes": 4}],
               "latency": {"ticks": 3000, "warmup": 300, "try_compile": True, "regime": "random-30"}},
    "scaling": {"levels": [10, 20, 50], "dspn_k": 32, "dspn_window": 100, "dspn_batch": 1024,
                "dspn_elems": 8.0e8,
                "wein_window": 32, "wein_hop": 8, "wein_batch": 1024,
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
    from .online import (OnlineEM, OnlineStructure, WindowedRefit, chunk_conditions, e_step, m_step,
                         tile_windows)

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

    # running statistics start from the offline training data, so the first M-step of an online
    # learner stays close to the offline model (a small sample would refit it from scratch)
    tr_tiles = tile_windows(train.seg, w)
    pick = np.sort(np.random.default_rng(seed).choice(len(tr_tiles), min(len(tr_tiles), int(oc["init_windows"])),
                                                      replace=False))
    init_stats, _ = e_step(model, _tiled_windows(x_train, tr_tiles[pick], w).to(dev))
    # control: the offline model after one closed-form M-step on those statistics, never adapted;
    # it separates the effect of EM (vs. Adam) from the effect of adaptation
    polished = copy.deepcopy(model)
    m_step(polished, init_stats, oc["prior"])
    val_starts = tile_windows(val.seg, w)

    class Frozen:
        def __init__(self, m):
            self.model = m

        def update(self, windows):
            pass

    def prequential(learner, windows: torch.Tensor, structure: bool = False) -> dict:
        n_chunks = len(windows) // chunk
        if oc.get("max_chunks"):
            n_chunks = min(n_chunks, int(oc["max_chunks"]))
        ll, ll_obs, secs, ks, alarms = [], [], [], [], []
        if isinstance(learner, Frozen):
            learner_kind = "frozen"
        else:
            learner_kind = "adaptive"
        for q in range(n_chunks):
            wq = windows[q * chunk:(q + 1) * chunk].to(dev)
            mdl = learner.model if learner is not None else model
            with torch.no_grad():
                lp = mdl.log_prob(wq, torch.isnan(wq))
            n_obs = float((~torch.isnan(wq)).sum())
            ll.append(float(lp.mean()) / w)
            ll_obs.append(float(lp.sum()) / max(n_obs, 1.0))
            ks.append(mdl.n_states)
            if learner is None or learner_kind == "frozen":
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

    def masked_windows(stream, reg, salt: str):
        rseed = seed * 1000 + zlib.crc32((salt + reg.name).encode()) % 1000
        mask = make_mask(reg, len(stream), N_LOB, rseed, cfg["burst"]["mean_length"], cfg["burst"]["group"])
        xm = scaler.transform(masked_features(stream.lob, stream.seg, mask))
        return xm

    # eta chosen per regime on the validation stream masked the same way (validation follows the
    # training days in time); the static model's validation score shows how much of any gain is
    # adaptation to the masking itself rather than to the market
    eta_sel = {}
    for reg in parse_regimes(oc["regimes"]):
        vw = _tiled_windows(masked_windows(val, reg, "val-"), val_starts, w)
        scores = {}
        for e in oc["etas"]:
            scores[str(e)] = float(np.mean(prequential(OnlineEM(model, init_stats, float(e), oc["prior"]),
                                                       vw)["ll_per_tick"]))
        static_v = float(np.mean(prequential(None, vw)["ll_per_tick"]))
        best = float(max(scores, key=scores.get))
        eta_sel[reg.name] = {"scores": scores, "static": static_v, "eta": best}
        log(f"[online] validation {reg.name}: static {static_v:.4f}; "
            + ", ".join(f"eta={k} {v:.4f}" for k, v in scores.items()) + f" -> eta={best:g}")
    summary["eta_selection"] = eta_sel

    # market conditions of each test chunk, thresholds from training chunks
    tr_starts = tile_windows(train.seg, w)
    _, ref = chunk_conditions(train.lob, train.seg, tr_starts, w, chunk)
    te_starts = tile_windows(test.seg, w)
    conds, _ = chunk_conditions(test.lob, test.seg, te_starts, w, chunk, ref, oc["after_switch"])
    summary["condition_thresholds"] = ref
    summary["conditions"] = conds
    n_chunks = len(te_starts) // chunk
    if oc.get("max_chunks"):
        n_chunks = min(n_chunks, int(oc["max_chunks"]))
    summary["n_test_windows"], summary["n_chunks"] = int(len(te_starts)), int(n_chunks)

    sc = oc["structure"]
    results = {}
    for reg in parse_regimes(oc["regimes"]):
        t0 = time.time()
        eta = eta_sel[reg.name]["eta"]
        win = _tiled_windows(masked_windows(test, reg, ""), te_starts, w)
        learners = {
            "static": (None, False),
            "static, EM-polished (control)": (Frozen(polished), False),
            f"online EM (eta={eta:g})": (OnlineEM(model, init_stats, eta, oc["prior"]), False),
            "online structure": (OnlineStructure(model, init_stats, eta=eta, prior=oc["prior"],
                                                 k_min=sc["k_min"], k_max=sc["k_max"],
                                                 edit_every=sc["edit_every"], buffer_chunks=sc["buffer_chunks"],
                                                 holdout_chunks=sc["holdout_chunks"], refine_iters=sc["refine_iters"],
                                                 rho=sc["rho"], margin_se=sc["margin_se"],
                                                 prune_flow=sc["prune_flow"], corr=corr, ph=sc["ph"], seed=seed),
                                 True),
            "windowed refit": (WindowedRefit(model, oc["refit"]["every"], oc["refit"]["buffer_chunks"],
                                             oc["refit"]["iters"], oc["prior"]), False),
        }
        if reg.kind == "clean":  # step-size sensitivity, clean stream only
            for e2 in oc["etas"]:
                if float(e2) != eta:
                    learners[f"online EM (eta={float(e2):g})"] = (OnlineEM(model, init_stats, float(e2), oc["prior"]),
                                                                  False)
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
             "Online learners start from the expected statistics of "
             f"{s['config']['online']['init_windows']} training windows. The online-EM step size eta is chosen per "
             "regime on the validation stream masked the same way (prequential log p/tick; the static model's "
             "validation score shows how much of a gain is adaptation to the masking itself):", "",
             "| Regime | static | " + " | ".join(f"eta={e:g}" for e in s["config"]["online"]["etas"])
             + " | chosen |",
             "| :-- | --: |" + " --: |" * (len(s["config"]["online"]["etas"]) + 1)]
    for reg, es in s["eta_selection"].items():
        lines.append(f"| {reg} | {es['static']:.4f} | "
                     + " | ".join(f"{es['scores'][str(e)]:.4f}" for e in s["config"]["online"]["etas"])
                     + f" | {es['eta']:g} |")
    lines += ["", "Standard errors are batch means over blocks of 5 chunks (chunk-level gains are serially "
              "correlated). Log-likelihoods compare learners within a regime only: masked features are "
              "different variables (relative prices use the last known mid).", ""]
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
            n_try = sum(1 for e in st["edits"] for t in e["tried"] if t.get("valid"))
            lines += ["", f"Structure: {len(st['edits'])} edit rounds "
                          f"({sum(e['reason'] == 'drift' for e in st['edits'])} triggered by drift alarms), "
                          f"{n_try} candidate edits, {len(acc)} accepted (paired gain > "
                          f"{s['config']['online']['structure']['margin_se']:g} se on the hold-out against both the "
                          f"refitted control and the incumbent), K {st['k'][0]} -> {st['k'][-1]}; template valid after "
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
    # training anchors come from a simulated lossy feed (values stay clean), so they are as stale
    # as the anchors the models meet at test time
    areg = parse_regimes([cc["anchor_regime"]])[0]
    tr_amask = make_mask(areg, len(train), N_LOB, seed + 21, cfg["burst"]["mean_length"], cfg["burst"]["group"])
    va_amask = make_mask(areg, len(val), N_LOB, seed + 22, cfg["burst"]["mean_length"], cfg["burst"]["group"])
    ok_tr = ~np.isnan(last_known_mid(train.lob, train.seg, tr_amask))
    tr_starts = valid_starts(train.seg, w, ok_tr, int(cc["train_stride"]))
    book = AnchoredBook(w).fit(train.lob, train.seg, tr_starts, anchor_mask=tr_amask)
    z_tr, _, _ = book.windows(train.lob, train.seg, tr_starts, anchor_mask=tr_amask)
    va_starts = valid_starts(val.seg, w, ~np.isnan(last_known_mid(val.lob, val.seg, va_amask)), w)
    z_va, _, _ = book.windows(val.lob, val.seg, va_starts, anchor_mask=va_amask)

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
    lam_scores, lam_detail = {}, {}
    for lam in cc["lambdas"]:
        key = ("two-phase: phase 1 + 2 (DSPN)" if lam == 0
               else f"two-phase: phase 1 + 2 (DSPN + WEin, lambda={lam:g})")
        err = completion_errors(vres[key], v_clean, v_m, book)
        lam_scores[str(lam)] = err["mid_rmse"]  # the quantity the spectral prior acts on
        lam_detail[str(lam)] = {"mid_rmse": err["mid_rmse"], "price_rmse": err["price_rmse"],
                                "volume_rmse": err["volume_rmse"], "rmse_std": overall_rmse(vres[key], v_clean, v_m)}
    lam_best = float(min(lam_scores, key=lam_scores.get))
    summary["lambda_validation_mid_rmse"], summary["lambda_validation"] = lam_scores, lam_detail
    summary["lambda"] = lam_best
    log(f"[completion] validation by lambda {lam_detail}; chosen {lam_best:g}")
    lams = sorted({0.0, lam_best} | ({1.0} if lam_best == 0 else set()))

    # one common set of test windows for every regime: those whose anchor exists under all masks
    regs = parse_regimes(cc["regimes"])
    masks = {}
    km = np.ones(len(test), dtype=bool)
    for reg in regs:
        rseed = seed * 1000 + zlib.crc32(("completion-" + reg.name).encode()) % 1000
        masks[reg.name] = make_mask(reg, len(test), N_LOB, rseed, cfg["burst"]["mean_length"], cfg["burst"]["group"])
        km &= ~np.isnan(last_known_mid(test.lob, test.seg, masks[reg.name]))
    st = valid_starts(test.seg, w, km, w)
    if len(st) > cc["max_test_windows"]:
        st = np.sort(rng.choice(st, int(cc["max_test_windows"]), replace=False))
    summary["n_test_windows"] = int(len(st))
    rows = []
    for reg in regs:
        t0 = time.time()
        mask = masks[reg.name]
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
             f"windows under {cc['select_regime']} by mid-price RMSE (bps): "
             + ", ".join(f"{k}: {v:.3f}" for k, v in s["lambda_validation_mid_rmse"].items()) + ".", "",
             f"All regimes use the same {s['n_test_windows']} test windows. Training windows use anchors from a "
             f"simulated {cc['anchor_regime']} feed, so train and test anchors are equally stale. Errors on masked "
             "entries only: prices and mid in basis points from the anchor, volumes in log1p(v / median) units. "
             "Best error per regime in bold. The last column is the DSPN log-likelihood of the completed "
             "window, which the two-phase methods maximise; it is not an accuracy measure.", ""]
    regs = list(dict.fromkeys(r["regime"] for r in s["rows"]))
    cols = [("price_rmse", "price RMSE"), ("price_mae", "price MAE"), ("mid_rmse", "mid RMSE"),
            ("mid_mae", "mid MAE"), ("volume_rmse", "volume RMSE"), ("volume_mae", "volume MAE"),
            ("dspn_logp_per_tick", "objective: log p_DSPN / tick")]
    for reg in regs:
        rr = [r for r in s["rows"] if r["regime"] == reg]
        lines += [f"## {reg} (missing {100 * rr[0]['missing_rate']:.1f}% of entries, {rr[0]['n_windows']} windows)", "",
                  "| Method | " + " | ".join(c[1] for c in cols) + " |",
                  "| :-- |" + " --: |" * len(cols)]
        best = {}
        for key, _ in cols:
            vals = [r[key] for r in rr if np.isfinite(r[key])]
            best[key] = None if key == "dspn_logp_per_tick" or not vals else min(vals)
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
    def diff(r, m):
        v = r.get(m, {}).get("max_abs_diff_vs_eager")
        return "-" if v is None else f"{v:.1e}"

    def rate(r, m):
        v = r.get(m, {})
        return f"{v['gb_per_s']:.3f}" if "gb_per_s" in v else ("n/a" if not v else "failed")

    lines = ["# GPU execution engine: throughput on deep books", "",
             f"Device: {s['device']}, torch {s['torch']}. float32 model input in GB/s (10^9 bytes/s); "
             "levels above 10 are synthetic (see `engine.py`). Error: largest relative deviation of the "
             "float32 log-likelihood from a float64 evaluation of the same circuit.", "",
             "| Workload | Levels | Features | Batch | eager | CUDA graph | torch.compile | best GB/s | "
             "max rel. error | max abs. diff vs eager (graph / compile) | peak GPU mem (GB) | notes |",
             "| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | :-- |"]
    for r in s["rows"]:
        if "error" in r and "eager" not in r:
            lines.append(f"| {r['kind']} | {r['levels']} | {r['features']} | - | - | - | - | - | - | - | - | {r['error']} |")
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
                     f"{r['max_rel_err_fp32']:.1e} | {diff(r, 'cuda_graph')} / {diff(r, 'compile')} | "
                     f"{r['peak_mem_gb']:.2f} | {note} |")
    comp = [r.get("compile", {}).get("error") for r in s["rows"] if r.get("compile", {}).get("error")]
    if comp:
        lines += ["", f"torch.compile failed on this host: `{comp[0][:160]}`"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =================================================================== labels
def run_labels(cfg: dict) -> dict:
    """Label-aware top networks vs. the medium milestone's last-slice head (same protocol)."""
    from .label_heads import make_head, path_top_network_valid, tick_fn
    from .medium import _labels, _valid, class_metrics, class_weights

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "log.txt")
    seed, dev = int(cfg["seed"]), _device(cfg)
    torch.manual_seed(seed)
    np.random.seed(seed)
    lc = cfg["labels"]
    log(f"[labels] device={dev} torch={torch.__version__} config={json.dumps(cfg)}")
    t_start = time.time()
    train, val, test = load_splits(cfg["data_dir"], cfg["val_fraction"], HORIZONS)
    hcols = [HORIZONS.index(h) for h in lc["label_horizons"]]
    window, ty = int(lc["window"]), int(lc["future_margin"])
    f_train = make_features(train.lob, train.seg)
    scaler = FeatureScaler().fit(f_train)
    x_train, x_val = scaler.transform(f_train), scaler.transform(make_features(val.lob, val.seg))
    lab_train, lab_val, lab_test = _labels(train, hcols), _labels(val, hcols), _labels(test, hcols)
    idx_train, idx_val = _valid(train, window, ty), _valid(val, window, ty)
    idx_test = _valid(test, window, ty)[::int(lc["eval_stride"])]
    rng = np.random.default_rng(seed)
    if lc["max_val_windows"] and len(idx_val) > lc["max_val_windows"]:
        idx_val = np.sort(rng.choice(idx_val, lc["max_val_windows"], replace=False))
    cw_t = torch.as_tensor(class_weights(lab_train[idx_train]), dtype=torch.float32, device=dev)
    n_feat, n_h = x_train.shape[1], len(hcols)
    summary: dict = {"config": cfg, "data": {"train_windows": int(len(idx_train)), "val_windows": int(len(idx_val)),
                                             "test_windows": int(len(idx_test))}}

    # shared generative base: Algorithms 1-3 exactly as in the medium run
    sc = lc["structure"]

    def make_base(k: int) -> TemplateDSPN:
        m = TemplateDSPN(n_feat, k, sc["n_comp"], n_horizons=0, std_min=sc["std_min"], std_max=sc["std_max"],
                         seed=seed).to(dev)
        m.init_from_data(x_train, seed)
        return m

    sw = int(sc["structure_window"])
    s_tr = Batcher(x_train, lab_train, _valid(train, sw, 0), sw, dev, torch.long, sc["structure_train_windows"], seed)
    s_va = Batcher(x_val, lab_val, _valid(val, sw, 0), sw, dev, torch.long, 5000, seed)
    corr = np.corrcoef(x_train[rng.choice(len(x_train), min(50000, len(x_train)), replace=False)].T)
    fit_kw = {"epochs": sc["structure_epochs"], "batch_size": sc["batch_size"], "lr": sc["structure_lr"],
              "patience": 2}
    t0 = time.time()
    base, trace = learn_structure(make_base, s_tr, s_va, corr, k_grid=sc["k_grid"], search_iters=sc["search_iters"],
                                  fit_kw=fit_kw, search_fit_kw=dict(fit_kw, epochs=sc["search_epochs"], patience=1),
                                  seed=seed, log=log)
    trace["seconds"] = time.time() - t0
    trace["k"] = base.n_states
    summary["structure"] = trace
    log(f"[labels] base DSPN K={base.n_states} ({trace['seconds']:.0f}s)")

    tr_b = Batcher(x_train, lab_train, idx_train, window, dev, torch.long, lc["max_train_windows"], seed)
    va_b = Batcher(x_val, lab_val, idx_val, window, dev, torch.long)
    fc = lc["fit"]
    models = {}
    for head in lc["heads"]:
        name = head["name"]
        kw = {k: v for k, v in head.items() if k not in ("name", "kind")}
        torch.manual_seed(seed)
        m = make_head(head["kind"], copy.deepcopy(base), n_h, seed=seed, **kw)
        t0 = time.time()
        m.fit(tr_b, va_b, gen_weight=fc["gen_weight"], class_weight=cw_t, epochs=fc["epochs"],
              batch_size=head.get("batch_size", fc["batch_size"]), lr=fc["lr"], patience=fc["patience"], log=log,
              name=name)
        m.eval()
        if head["kind"] == "path":
            valid = bool(path_top_network_valid(m) and check_unrolled(m, 3))
        else:
            valid = bool(all(check_template_invariance(*template_graph(m)).values()) and check_unrolled(m, 3))
        with torch.no_grad():
            vp = []
            for w, _ in va_b.batches(1024, shuffle=False):
                vp.append(m.class_log_prob(m.filter(w, torch.isnan(w))[1]).exp().cpu())
        vproba = torch.cat(vp).double().numpy()
        models[name] = m
        summary.setdefault("heads", {})[name] = {
            "kind": head["kind"], "params": {k: v for k, v in kw.items()}, "seconds": time.time() - t0,
            "history": m.history, "valid_circuit": valid, "circuit_size_T": int(m.circuit_size(window)),
            "n_parameters": int(sum(p.numel() for p in m.parameters())),
            "val": class_metrics(lab_val[idx_val], vproba)}
        log(f"[labels] {name}: val Macro-F1 {summary['heads'][name]['val']['macro_f1']:.3f}, valid={valid}, "
            f"{time.time() - t0:.0f}s")

    # evaluation under the medium milestone's regimes (one shared mask per regime)
    labels = lab_test[idx_test]
    it = torch.as_tensor(idx_test, device=dev)
    offs = torch.arange(-window + 1, 1, device=dev)
    rows = []
    for reg in parse_regimes(lc["regimes"]):
        rseed = seed * 1000 + zlib.crc32(reg.name.encode()) % 1000
        mask = make_mask(reg, len(test), N_LOB, rseed, cfg["burst"]["mean_length"], cfg["burst"]["group"])
        xm_t = torch.as_tensor(scaler.transform(masked_features(test.lob, test.seg, mask)), device=dev)
        for name, m in models.items():
            probs, lps = [], []
            with torch.no_grad():
                for s in range(0, len(it), 512):
                    w = xm_t[it[s:s + 512, None] + offs]
                    logp, post = m.filter(w, torch.isnan(w))
                    probs.append(m.class_log_prob(post).exp().cpu())
                    lps.append(logp.cpu())
            r = {"regime": reg.name, "regime_label": reg.label, "head": name,
                 "logp_per_tick": float(torch.cat(lps).mean()) / window}
            r.update(class_metrics(labels, torch.cat(probs).double().numpy()))
            rows.append(r)
        log(f"[labels] {reg.name}: " + ", ".join(f"{r['head']} F1 {r['macro_f1']:.3f}" for r in rows
                                                  if r["regime"] == reg.name))
    summary["rows"] = rows

    # batch-1 per-tick latency of each streaming classifier (one CPU thread)
    lat = lc["latency"]
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    lreg = parse_regimes([lat["regime"]])[0]
    mask = make_mask(lreg, len(test), N_LOB, seed + 7, cfg["burst"]["mean_length"], cfg["burst"]["group"])
    xs = scaler.transform(masked_features(test.lob, test.seg, mask))[: lat["ticks"] + lat["warmup"]]
    xt = torch.as_tensor(np.nan_to_num(xs), dtype=torch.float32)
    mt = torch.as_tensor(np.isnan(xs))
    summary["latency"] = {}
    for name, m in models.items():
        mc = copy.deepcopy(m).float().cpu().eval()
        res = {}
        for mode in ("eager", "compile"):
            fn = tick_fn(mc)
            if mode == "compile":
                if not lat["try_compile"]:
                    continue
                try:
                    fn = torch.compile(fn, dynamic=False)
                except Exception as exc:  # pragma: no cover - host dependent
                    res[mode] = {"error": str(exc)[:160]}
                    continue
            try:
                state, times = None, []
                with torch.no_grad():
                    for i in range(len(xt)):
                        t0 = time.perf_counter_ns()
                        state, _ = fn(state, xt[i:i + 1], mt[i:i + 1])
                        times.append(time.perf_counter_ns() - t0)
                us = np.asarray(times[lat["warmup"]:]) / 1e3
                res[mode] = {"p50_us": float(np.percentile(us, 50)), "p99_us": float(np.percentile(us, 99))}
            except Exception as exc:  # compiled first tick has a different state shape on some hosts
                res[mode] = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
        summary["latency"][name] = res
        log(f"[labels] latency {name}: {res}")
    torch.set_num_threads(n_threads)
    summary["seconds"] = time.time() - t_start
    (out / "labels.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    write_labels_report(out / "labels.md", [summary])
    log(f"[labels] done in {summary['seconds'] / 60:.1f} min")
    return summary


def _ms(vals):
    v = np.asarray(vals, dtype=float)
    if len(v) == 1:
        return f"{v[0]:.3f}"
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


def write_labels_report(path: Path, runs: list[dict]) -> None:
    """Mean ± sd over runs (seeds) of Macro-F1, test log P(c | x) and ECE per head and regime."""
    s0 = runs[0]
    heads = list(s0["heads"])
    regs = list(dict.fromkeys(r["regime"] for r in s0["rows"]))
    labels_of = {r["regime"]: r["regime_label"] for r in s0["rows"]}
    n = len(runs)
    lines = [f"# Label-aware top networks vs. the last-slice head ({'mean ± sd over ' + str(n) + ' seeds' if n > 1 else 'one seed'})",
             "",
             "Same protocol as the medium milestone: FI-2010 NoAuction/DecPre, train days 1-7, test days 8-10, "
             f"windows of {s0['config']['labels']['window']} snapshots, every "
             f"{s0['config']['labels']['eval_stride']}th test window ({s0['data']['test_windows']}), labels at "
             "10/50/100 events, one shared mask over the raw book per regime. Every head starts from the same "
             "structure-learned DSPN (K = " + ", ".join(str(r["structure"]["k"]) for r in runs) + ") and gets the "
             "same hybrid training (generative weight 1 plus the inverse-frequency weighted label term).", "",
             "## Circuits", "",
             "| Head | valid circuit | parameters | circuit edges over T | val Macro-F1 | p50 / p99 tick latency, eager (µs) | "
             "p50 / p99, torch.compile (µs) |",
             "| :-- | :-- | --: | --: | --: | --: | --: |"]
    for h in heads:
        hh = [r["heads"][h] for r in runs]
        lat = [r["latency"].get(h, {}) for r in runs]

        def latcell(mode):
            ok = [l_[mode] for l_ in lat if "p99_us" in l_.get(mode, {})]
            if not ok:
                return "n/a"
            return f"{np.mean([o['p50_us'] for o in ok]):.0f} / {np.mean([o['p99_us'] for o in ok]):.0f}"

        lines.append(f"| {h} | {all(x['valid_circuit'] for x in hh)} | "
                     f"{int(np.mean([x['n_parameters'] for x in hh])):,} | {int(np.mean([x['circuit_size_T'] for x in hh])):,} | "
                     f"{_ms([x['val']['macro_f1'] for x in hh])} | {latcell('eager')} | {latcell('compile')} |")
    for key, title in (("macro_f1", "Macro-F1 (mean over horizons)"), ("class_ll", "Test log P(c | x)"),
                       ("ece", "ECE"), ("logp_per_tick", "log p(x_O) per tick")):
        lines += ["", f"## {title}", "", "| Head | " + " | ".join(labels_of[g] for g in regs) + " |",
                  "| :-- |" + " --: |" * len(regs)]
        for h in heads:
            cells = []
            for g in regs:
                vals = [r[key] for run in runs for r in run["rows"] if r["head"] == h and r["regime"] == g]
                cells.append(_ms(vals))
            lines.append(f"| {h} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate_labels(run_dirs: list[str], out: str) -> None:
    runs = [json.loads((Path(d) / "labels.json").read_text(encoding="utf-8")) for d in run_dirs]
    Path(out).mkdir(parents=True, exist_ok=True)
    write_labels_report(Path(out) / "labels.md", runs)


# ===================================================================== main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=["online", "completion", "scaling", "labels", "labels-aggregate"])
    ap.add_argument("runs", nargs="*", help="run directories (labels-aggregate only)")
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
    if args.study == "labels-aggregate":
        aggregate_labels(args.runs, args.out or "results/stretch")
        return
    {"online": run_online, "completion": run_completion, "scaling": run_scaling,
     "labels": run_labels}[args.study](cfg)


if __name__ == "__main__":
    main()
