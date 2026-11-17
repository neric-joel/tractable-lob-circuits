"""Markdown, CSV, JSON and (when matplotlib is installed) figures for the medium milestone."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np


def _fmt(v, nd=4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "N/A"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _table(rows: list[dict], cols: list[tuple[str, str]], nd=4) -> str:
    head = "| " + " | ".join(c[1] for c in cols) + " |"
    sep = "| " + " | ".join(":---" for _ in cols) + " |"
    body = ["| " + " | ".join(_fmt(r.get(c[0]), nd) for c in cols) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _pivot(rows, metric, regimes) -> list[dict]:
    out = {}
    for r in rows:
        key = (r["model"], r["strategy"])
        out.setdefault(key, {"model": r["model"], "strategy": r["strategy"]})[r["regime"]] = r.get(metric)
    return list(out.values())


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_medium_reports(out_dir: Path, rows, pwn_rows, llrs_rows, summary, log=print) -> None:
    out_dir = Path(out_dir)
    _write_csv(out_dir / "classification.csv", rows)
    _write_csv(out_dir / "pwn_forecast.csv", pwn_rows)
    _write_csv(out_dir / "llrs.csv", llrs_rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    regimes = list(dict.fromkeys(r["regime"] for r in rows))
    labels = {r["regime"]: r["regime_label"] for r in rows}
    lines = ["# Medium milestone results: DSPN + PWN vs. DeepLOB and GRU on FI-2010", ""]
    d = summary.get("data", {})
    lines += [f"Test windows: {d.get('test_windows')} (every {summary['config']['eval_stride']}th), "
              f"window T = {summary['config']['window']}, label horizons "
              f"{summary['config']['label_horizons']} snapshots (= 10, 50, 100 events). "
              f"Training class prior (up, stationary, down) per horizon: "
              f"{np.round(np.asarray(d.get('train_class_prior', [])), 3).tolist()}.", ""]

    lines += ["## 1. Classification across dropout regimes (mean over the three horizons)", ""]
    lines += [_table([r for r in rows],
                     [("model", "Model"), ("strategy", "Missing-data strategy"), ("regime_label", "Masking"),
                      ("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"), ("class_ll", "Test log P(c|x)"),
                      ("brier", "Brier"), ("ece", "ECE")]), ""]
    lines += ["### Macro-F1 by regime", ""]
    piv = _pivot(rows, "macro_f1", regimes)
    lines += [_table(piv, [("model", "Model"), ("strategy", "Strategy"),
                           *[(g, labels[g]) for g in regimes]], nd=3), ""]

    lines += ["## 2. DSPN exact marginal log-likelihood log P(X_O)", "",
              "Missing entries are marginalised exactly (their leaves are set to 1).", ""]
    lines += [_table([r for r in rows if r["model"] == "DSPN"],
                     [("regime_label", "Masking"), ("missing_rate", "Book entries missing"),
                      ("feature_missing_rate", "Inputs unknown"), ("logp_per_tick", "log P(x_O) / tick"),
                      ("logp_per_obs", "log P(x_O) / observed entry")]), ""]

    lines += ["## 3. PWN forecasts of the next mid-price returns (bps)", "",
              f"Outlier windows: a future return beyond {summary['config']['pwn']['outlier_sigma']} "
              f"training standard deviations ({summary.get('test_outlier_fraction', float('nan')):.1%} "
              f"of clean test windows).", ""]
    lines += [_table(pwn_rows, [("model", "Model"), ("strategy", "Context imputation"), ("regime_label", "Masking"),
                                ("mse_path", "MSE"), ("mae_path", "MAE"), ("median_ae", "Median AE"),
                                ("mse_normal", "MSE normal"), ("mse_outlier", "MSE outlier"),
                                ("mae_normal", "MAE normal"), ("mae_outlier", "MAE outlier"),
                                ("mae_y_x1e4", "MAE y^k (x1e-4)")]), ""]

    lines += ["## 4. Uncertainty: LLRS", "",
              "AUROC of LLRS for flagging the worst 10% forecast errors (per window: max over steps; "
              "per step), and for flagging outlier windows.", ""]
    lines += [_table(llrs_rows, [("model", "Model"), ("strategy", "Context imputation"), ("regime_label", "Masking"),
                                 ("llrs_mean", "Mean LLRS"), ("llrs_frac_ge1", "Share LLRS >= 1"),
                                 ("auroc_tail_sample", "AUROC tail (window)"),
                                 ("auroc_tail_step", "AUROC tail (step)"), ("auroc_outlier", "AUROC outlier"),
                                 ("spearman_err", "Spearman(LLRS, |err|)")]), ""]

    ds = summary.get("dspn", {})
    lines += ["## 5. DSPN structure and invariance", ""]
    lines += ["Algorithm 1 (increasing K):", "",
              _table(ds.get("k_search", []), [("k", "K"), ("val_loglik_per_tick", "val log p(x)/tick")]), ""]
    lines += ["Algorithms 2-3 (local search over product-node partitions):", "",
              _table(ds.get("local_search", []), [("iter", "Iter"), ("node", "Node"), ("n_blocks", "Blocks"),
                                                  ("largest_blocks", "Largest blocks"),
                                                  ("val_loglik_per_tick", "val log p(x)/tick"),
                                                  ("control_val_loglik_per_tick", "control (same steps)"),
                                                  ("accepted", "Accepted")]), ""]
    lines += [f"Invariance conditions on the learned template: {ds.get('invariance')}.",
              f"Unrolled networks complete and decomposable: {ds.get('unrolled_valid')}.",
              f"Circuit size over T = {summary['config']['window']}: {ds.get('circuit_size_T')} edges.", ""]

    lat = summary.get("latency", {})
    lines += ["## 6. Batch-size-1 latency of the DSPN per-tick update (CPU, one thread)", ""]
    lrows = [dict(impl=k, **v) for k, v in lat.items() if isinstance(v, dict) and "p50_us" in v]
    lines += [_table(lrows, [("impl", "Implementation"), ("p50_us", "p50 (us)"), ("p95_us", "p95 (us)"),
                             ("p99_us", "p99 (us)"), ("mean_us", "mean (us)"), ("n_ticks", "Ticks")], nd=1), ""]
    lines += [f"Template slice: {lat.get('template_edges')} edges, about {lat.get('template_flops')} "
              f"floating-point operations per tick; masking regime {lat.get('regime')}.", ""]
    if isinstance(lat.get("torch_compile"), dict) and "error" in lat["torch_compile"]:
        lines += [f"torch.compile was unavailable: {lat['torch_compile']['error']}", ""]
    (out_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
    try:
        _figures(out_dir, rows, pwn_rows, llrs_rows, summary, regimes, labels)
    except ImportError:
        log("[report] matplotlib not installed: figures skipped")


def _figures(out_dir, rows, pwn_rows, llrs_rows, summary, regimes, labels) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, kind in zip(axes, ("random", "burst")):
        regs = ["clean"] + [g for g in regimes if g.startswith(kind)]
        rates = [0 if g == "clean" else int(g.split("-")[1]) for g in regs]
        for key in dict.fromkeys((r["model"], r["strategy"]) for r in rows):
            vals = [next((r["macro_f1"] for r in rows if (r["model"], r["strategy"]) == key and r["regime"] == g),
                         np.nan) for g in regs]
            ax.plot(rates, vals, marker="o", label=f"{key[0]} ({key[1]})")
        ax.set_title(f"{kind} dropout")
        ax.set_xlabel("missing book entries (%)")
    axes[0].set_ylabel("Macro-F1 (mean over horizons)")
    axes[1].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_dropout_macro_f1.png", dpi=150)
    plt.close(fig)

    lat = summary.get("latency", {})
    lrows = {k: v for k, v in lat.items() if isinstance(v, dict) and "p50_us" in v}
    if lrows:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(list(lrows), [v["p50_us"] for v in lrows.values()], label="p50")
        ax.scatter(list(lrows), [v["p99_us"] for v in lrows.values()], color="k", label="p99", zorder=3)
        ax.axhline(1000, color="r", ls="--", label="1 ms")
        ax.set_ylabel("microseconds per tick")
        ax.set_yscale("log")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "fig_latency.png", dpi=150)
        plt.close(fig)

    ps = out_dir / "per_sample_clean.npz"
    if ps.exists():
        z = np.load(ps)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for v, c in (("MSE", "tab:blue"), ("WFLoss", "tab:orange")):
            if f"{v}_abs_err" in z:
                axes[0].scatter(z[f"{v}_llrs_max"], z[f"{v}_abs_err"], s=2, alpha=0.3, color=c, label=v)
        axes[0].set_xlabel("max LLRS over the forecast")
        axes[0].set_ylabel("mean |error| (bps)")
        axes[0].legend()
        if "WFLoss_llrs_max" in z:
            n = min(2000, len(z["WFLoss_llrs_max"]))
            axes[1].plot(z["WFLoss_llrs_max"][:n], lw=0.6, label="LLRS (max over steps)")
            ax2 = axes[1].twinx()
            ax2.plot(np.abs(z["fut"][:n]).max(1), lw=0.6, color="tab:red", alpha=0.6,
                     label="max |future return| (bps)")
            axes[1].set_xlabel("test window (time order)")
            axes[1].set_ylabel("LLRS")
            ax2.set_ylabel("|return| (bps)")
        fig.tight_layout()
        fig.savefig(out_dir / "fig_llrs.png", dpi=150)
        plt.close(fig)
