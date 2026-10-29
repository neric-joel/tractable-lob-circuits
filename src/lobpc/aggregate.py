"""Aggregate several runs (e.g. different seeds) into mean and standard deviation per row.

Usage: ``python -m lobpc.aggregate runs/seed-0 runs/seed-1 runs/seed-2 --out results/seeds``.
Each run directory must contain the ``results.json`` written by ``lobpc.experiment``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .report import markdown_table, plan_table

METRICS = ("missing_rate", "feature_missing_rate", "logp_xo", "nll_y", "mae_x1e4", "mrec_auc",
           "rmse_x1e4")


def load_runs(dirs: list[str | Path]) -> list[list[dict]]:
    return [json.loads((Path(d) / "results.json").read_text()) for d in dirs]


def aggregate(runs: list[list[dict]]) -> list[dict]:
    """Mean and sample standard deviation of each metric, row by row (keyed by
    model, strategy and regime; order of the first run)."""
    groups: dict[tuple, list[dict]] = {}
    for rows in runs:
        for r in rows:
            groups.setdefault((r["model"], r["strategy"], r["regime"]), []).append(r)
    out = []
    for (model, strategy, regime), rs in groups.items():
        row = {"model": model, "strategy": strategy, "regime": regime,
               "masking": rs[0]["masking"], "n_runs": len(rs)}
        for m in METRICS:
            vals = np.array([r[m] for r in rs if r.get(m) is not None], dtype=float)
            if len(vals) == 0:
                row[m] = None
                continue
            row[m] = float(vals.mean())
            row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out.append(row)
    return out


def write_seed_reports(agg: list[dict], out: str | Path) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    keys = ["model", "strategy", "regime", "masking", "n_runs"] + [
        k for m in METRICS for k in (m, f"{m}_std")]
    with open(out / "seeds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(agg)
    n = max(r["n_runs"] for r in agg)
    md = [f"## Mean ± standard deviation over {n} runs", "",
          "Each run uses a different seed for model initialisation, the structure-learning",
          "sample and the test masks.", "",
          "### Project-plan layout", "", plan_table(agg), "",
          "### All rows", "", markdown_table(agg), ""]
    (out / "seeds.md").write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", help="run directories containing results.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    agg = aggregate(load_runs(args.runs))
    write_seed_reports(agg, args.out)
    print(f"aggregated {len(args.runs)} runs, {len(agg)} rows -> {args.out}")


if __name__ == "__main__":
    main()
