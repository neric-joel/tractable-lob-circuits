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
    ("Book entries missing", "missing_rate"),
    ("Inputs unknown", "feature_missing_rate"),
    ("log P(X_O) (nats/sample)", "logp_xo"),
    ("Target NLL, 0.1 bp bins (nats/horizon)", "nll_y"),
    ("MAE (x 10^-4)", "mae_x1e4"),
    ("MREC AUC", "mrec_auc"),
    ("RMSE of E[y] (x 10^-4)", "rmse_x1e4"),
]


def _fmt(v, key: str, std: float | None = None) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, str):
        return v
    if key in ("missing_rate", "feature_missing_rate"):
        return f"{100 * v:.1f}%"
    spec = ".2f" if key == "logp_xo" else ".4f"
    text = format(v, spec)
    return text if std is None else f"{text} ± {format(std, spec)}"


def _cell(r: dict, key: str) -> str:
    """Formatted value; aggregated rows carry ``<key>_std`` and print as mean ± std."""
    return _fmt(r.get(key), key, r.get(f"{key}_std"))


BOLD_BEST = {"nll_y": min, "mae_x1e4": min, "mrec_auc": max, "rmse_x1e4": min}

# Rows of the comparison table laid out in the project plan: the PC at several masking
# levels and each baseline under its planned missing-data strategy.
PLAN_ROWS = [
    ("Static PC", "Exact marginalisation", "clean"),
    ("Static PC", "Exact marginalisation", "random-10"),
    ("Static PC", "Exact marginalisation", "random-30"),
    ("Static PC", "Exact marginalisation", "burst-30"),
    ("GRU-GBN", "Mean imputation (history) + exact GBN (current)", "random-30"),
    ("GRU-GBN", "Forward-fill (history) + exact GBN (current)", "random-30"),
    ("Gaussian Naive Bayes", "Mean imputation", "random-30"),
    ("Standard GRU", "Forward-fill", "burst-30"),
    ("Unconditional (training) predictor", "-", "clean"),
]
PLAN_STRATEGY = {
    "-": "None needed (uses no features)",
    "Exact marginalisation": "Exact marginalisation (missing leaves = 1)",
    "Mean imputation (history) + exact GBN (current)": "Mean imputation (history)",
    "Forward-fill (history) + exact GBN (current)": "Forward-fill (history)",
}


def plan_table(rows: list[dict]) -> str:
    """The comparison in the layout of the project plan (one row per planned configuration)."""
    index = {(r["model"], r["strategy"], r["regime"]): r for r in rows}
    lines = ["| Model Architecture | Missing Data Strategy | Masking Level | "
             "Exact Marginal Log-Likelihood log P(X_O) | MAE (x 10^-4) | MREC AUC |",
             "| :--- | :--- | :--- | :--- | :--- | :--- |"]
    for model, strategy, regime in PLAN_ROWS:
        r = index.get((model, strategy, regime))
        if r is None:
            continue
        reference = strategy == "-"
        if reference:
            logp = "N/A"
        elif r.get("logp_xo") is None:
            logp = "N/A (discriminative)"
        else:
            logp = _cell(r, "logp_xo") + (
                " (exact)" if model == "Static PC"
                else " (imputed input)" if model == "Gaussian Naive Bayes" else " (imputed history)")
        masking = "Any (identical in every regime)" if reference else r["masking"]
        lines.append(f"| {model} | {PLAN_STRATEGY.get(strategy, strategy)} | {masking} | "
                     f"{logp} | {_cell(r, 'mae_x1e4')} | {_cell(r, 'mrec_auc')} |")
    return "\n".join(lines)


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
            cell = _cell(r, key)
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
    md = ["## Summary (project-plan layout)", "", plan_table(rows), "",
          "The unconditional reference and every other strategy are in the full table below.", "",
          "## Baseline comparison", "", markdown_table(rows), "",
          "Masks are drawn over the 40 raw book entries and applied before the features are",
          "derived. A missing best price leaves the mid unknown: the remaining prices are then",
          "measured from the last known mid, and the mid return is unknown. \"Inputs unknown\"",
          "is the resulting share of the 41 model inputs that are missing.", "",
          "Bold marks the best value of each metric within a masking regime. MAE and MREC score",
          "each model's point forecast (the predictive median unless configured otherwise);",
          "RMSE scores the expected prediction E[y | evidence]. Target NLL is -log P(|Y - y| <= 0.1 bp)",
          "per horizon under each model's predictive distribution (empirical training",
          "distribution for the unconditional predictor).", "",
          "## MAE per horizon (x 10^-4)", "", horizon_table(rows), ""]
    (out / "results.md").write_text("\n".join(md), encoding="utf-8")
