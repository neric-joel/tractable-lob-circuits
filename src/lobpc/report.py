"""Write experiment results as CSV, JSON and a Markdown comparison table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .data import HORIZONS

MAIN_COLS = [
    ("Model", "model"),
    ("Missing-data strategy", "strategy"),
    ("Masking", "masking"),
    ("Missing rate", "missing_rate"),
    ("log P(X_O) (nats/sample)", "logp_xo"),
    ("Target NLL, 0.1 bp bins (nats/horizon)", "nll_y"),
    ("MAE (x 10^-4)", "mae_x1e4"),
    ("MREC AUC", "mrec_auc"),
    ("RMSE of E[y] (x 10^-4)", "rmse_x1e4"),
]


def _fmt(v, key: str) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, str):
        return v
    if key == "missing_rate":
        return f"{100 * v:.1f}%"
    if key in ("logp_xo",):
        return f"{v:.2f}"
    return f"{v:.4f}"


BOLD_BEST = {"nll_y": min, "mae_x1e4": min, "mrec_auc": max, "rmse_x1e4": min}


def markdown_table(rows: list[dict]) -> str:
    best = {}
    for key, pick in BOLD_BEST.items():
        for g in {r["regime"] for r in rows}:
            vals = [r[key] for r in rows if r["regime"] == g and r.get(key) is not None]
            best[key, g] = pick(vals) if vals else None
    head = "| " + " | ".join(c for c, _ in MAIN_COLS) + " |"
    sep = "| " + " | ".join(":---" for _ in MAIN_COLS) + " |"
    lines = [head, sep]
    for r in rows:
        cells = []
        for _, key in MAIN_COLS:
            cell = _fmt(r.get(key), key)
            if key in BOLD_BEST and r.get(key) is not None and r[key] == best[key, r["regime"]]:
                cell = f"**{cell}**"
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def horizon_table(rows: list[dict]) -> str:
    cols = [f"k={k}" for k in HORIZONS]
    lines = ["| Model | Strategy | Masking | " + " | ".join(cols) + " |",
             "| :--- | :--- | :--- | " + " | ".join(":---" for _ in cols) + " |"]
    for r in rows:
        vals = " | ".join(f"{r[f'mae_k{k}']:.4f}" for k in HORIZONS)
        lines.append(f"| {r['model']} | {r['strategy']} | {r['masking']} | {vals} |")
    return "\n".join(lines)


def write_reports(rows: list[dict], out: Path) -> None:
    out = Path(out)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in dict(MAIN_COLS).values(), k))
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    md = ["## Baseline comparison", "", markdown_table(rows), "",
          "Bold marks the best value of each metric within a masking regime. MAE and MREC score",
          "each model's point forecast (the predictive median unless configured otherwise);",
          "RMSE scores the expected prediction E[y | evidence]. Target NLL is -log P(|Y - y| <= 0.1 bp)",
          "per horizon under each model's predictive distribution (empirical training",
          "distribution for the unconditional predictor).", "",
          "## MAE per horizon (x 10^-4)", "", horizon_table(rows), ""]
    (out / "results.md").write_text("\n".join(md))
