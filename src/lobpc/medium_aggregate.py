"""Aggregate several medium-milestone runs (one per seed) into mean +- sd tables.

Usage: python -m lobpc.medium_aggregate runs/v2-seed0 runs/v2-seed1 runs/v2-seed2 --out results/medium
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

KEY = ("model", "strategy", "regime")


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def aggregate(rows_per_run: list[list[dict]]) -> list[dict]:
    groups: dict = defaultdict(list)
    order = []
    for rows in rows_per_run:
        for r in rows:
            k = tuple(r[c] for c in KEY)
            if k not in groups:
                order.append(k)
            groups[k].append(r)
    out = []
    for k in order:
        rs = groups[k]
        agg = {c: rs[0][c] for c in (*KEY, "regime_label")}
        agg["n_runs"] = len(rs)
        for col in rs[0]:
            if col in agg:
                continue
            vals = [_num(r.get(col)) for r in rs]
            vals = [v for v in vals if v is not None and np.isfinite(v)]
            if vals:
                agg[col] = float(np.mean(vals))
                agg[col + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out.append(agg)
    return out


def _pm(r, col, nd=3):
    if col not in r:
        return "N/A"
    return f"{r[col]:.{nd}f} ± {r.get(col + '_sd', 0.0):.{nd}f}"


def _pivot(rows, col, nd=3):
    regimes = list(dict.fromkeys(r["regime"] for r in rows))
    labels = {r["regime"]: r["regime_label"] for r in rows}
    keys = list(dict.fromkeys((r["model"], r["strategy"]) for r in rows))
    lines = ["| Model | Strategy | " + " | ".join(labels[g] for g in regimes) + " |",
             "| :--- | :--- | " + " | ".join(":---" for _ in regimes) + " |"]
    for key in keys:
        cells = []
        for g in regimes:
            r = next((x for x in rows if (x["model"], x["strategy"], x["regime"]) == (*key, g)), None)
            cells.append(_pm(r, col, nd) if r else "")
        lines.append(f"| {key[0]} | {key[1]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _table(rows, cols, nd=3):
    lines = ["| " + " | ".join(h for _, h in cols) + " |", "| " + " | ".join(":---" for _ in cols) + " |"]
    for r in rows:
        cells = [str(r.get(c, "")) if c in ("model", "strategy", "regime_label") else _pm(r, c, nd)
                 for c, _ in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/medium")
    args = ap.parse_args()
    runs = [Path(r) for r in args.runs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cls = aggregate([_read(r / "classification.csv") for r in runs])
    pwn = aggregate([_read(r / "pwn_forecast.csv") for r in runs])
    llrs = aggregate([_read(r / "llrs.csv") for r in runs])
    summaries = [json.loads((r / "summary.json").read_text(encoding="utf-8")) for r in runs]
    for name, rows in (("classification", cls), ("pwn_forecast", pwn), ("llrs", llrs)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / f"{name}_seeds.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    lat = defaultdict(list)
    for s in summaries:
        for impl, v in s["latency"].items():
            if isinstance(v, dict) and "p50_us" in v:
                lat[impl].append(v)
    lines = [f"# Medium milestone: mean ± sd over {len(runs)} seeds", "",
             f"Runs: {', '.join(r.name for r in runs)}. Seeds change model initialisation, the "
             f"structure-search proposals, training subsamples and the test masks.", ""]
    lines += ["## Macro-F1 (mean over horizons 10/50/100 events)", "", _pivot(cls, "macro_f1"), ""]
    lines += ["## Test log P(c | x) of the classifiers", "",
              _pivot([r for r in cls if "class_ll" in r], "class_ll"), ""]
    lines += ["## ECE", "", _pivot([r for r in cls if "ece" in r], "ece"), ""]
    lines += ["## DSPN exact log P(x_O) per observed entry", "",
              _pivot([r for r in cls if r["model"] == "DSPN"], "logp_per_obs"), ""]
    lines += ["## PWN forecast error (bps^2 / bps)", "",
              _table([r for r in pwn if r["regime"] in ("clean", "random-30", "burst-30", "random-50")],
                     [("model", "Model"), ("strategy", "Imputation"), ("regime_label", "Masking"),
                      ("mse_path", "MSE"), ("mse_normal", "MSE normal"), ("mse_outlier", "MSE outlier"),
                      ("mae_path", "MAE"), ("median_ae", "Median AE")], nd=4), ""]
    lines += ["## LLRS", "",
              _table([r for r in llrs if r["regime"] in ("clean", "random-30", "burst-30", "random-50")],
                     [("model", "Model"), ("strategy", "Imputation"), ("regime_label", "Masking"),
                      ("auroc_tail_sample", "AUROC tail (window)"), ("auroc_outlier", "AUROC outlier"),
                      ("spearman_err", "Spearman")]), ""]
    lines += ["## DSPN per-tick latency (CPU, batch 1, one thread)", "",
              "| Implementation | p50 (us) | p95 (us) | p99 (us) |", "| :--- | :--- | :--- | :--- |"]
    for impl, vs in lat.items():
        cells = [f"{np.mean([v[q] for v in vs]):.1f} ± {np.std([v[q] for v in vs]):.1f}"
                 for q in ("p50_us", "p95_us", "p99_us")]
        lines.append(f"| {impl} | " + " | ".join(cells) + " |")
    ks = [s["dspn"]["k_search"][-1]["k"] if s["dspn"]["k_search"] else None for s in summaries]
    acc = [sum(x["accepted"] for x in s["dspn"]["local_search"]) for s in summaries]
    lines += ["", f"DSPN structure per seed: K tried up to {ks}; accepted local-search moves {acc}; "
              f"invariance all true: {[all(s['dspn']['invariance'].values()) for s in summaries]}.", ""]
    (out / "seeds.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out / 'seeds.md'}")


if __name__ == "__main__":
    main()
