import json

import pytest

from lobpc.aggregate import aggregate, load_runs, write_seed_reports
from lobpc.report import PLAN_ROWS, plan_table, write_reports


def _row(model, strategy, regime, mae, logp=-1.0):
    return {"model": model, "strategy": strategy, "regime": regime,
            "masking": {"clean": "0% (Clean)", "random-10": "10% Random", "random-30": "30% Random",
                        "burst-30": "30% Burst"}[regime],
            "missing_rate": 0.0, "logp_xo": logp, "nll_y": 2.0, "mae_x1e4": mae, "mrec_auc": 0.9,
            "rmse_x1e4": 2.4, **{f"mae_k{k}": mae for k in (1, 2, 3, 5, 10)},
            **{f"rec_k{k}": 0.9 for k in (1, 2, 3, 5, 10)}}


def _run(shift):
    rows = []
    for model, strategy, regime in PLAN_ROWS:
        no_logp = model == "Standard GRU" or strategy == "-"
        rows.append(_row(model, strategy, regime, 1.0 + shift, logp=None if no_logp else -1.0))
    return rows


def test_plan_table_has_the_planned_rows_in_order():
    table = plan_table(_run(0.0))
    lines = table.splitlines()
    assert lines[0].startswith("| Model Architecture | Missing Data Strategy | Masking Level")
    body = [l for l in lines[2:] if l.startswith("| ")]
    assert len(body) == len(PLAN_ROWS)
    assert "Static PC" in body[0] and "0% (Clean)" in body[0]
    assert "Standard GRU" in body[-2] and "30% Burst" in body[-2]
    assert "N/A (discriminative)" in body[-2]
    assert body[-1].startswith("| Unconditional") and "Any (identical in every regime)" in body[-1]


def test_aggregate_mean_and_std(tmp_path):
    runs = [_run(0.0), _run(0.2)]
    for i, rows in enumerate(runs):
        d = tmp_path / f"seed-{i}"
        d.mkdir()
        (d / "results.json").write_text(json.dumps(rows))
    loaded = load_runs([tmp_path / "seed-0", tmp_path / "seed-1"])
    agg = aggregate(loaded)
    r = agg[0]
    assert r["mae_x1e4"] == pytest.approx(1.1)
    assert r["mae_x1e4_std"] == pytest.approx((0.02) ** 0.5)
    assert r["n_runs"] == 2
    write_seed_reports(agg, tmp_path / "out")
    md = (tmp_path / "out" / "seeds.md").read_text()
    assert "±" in md and (tmp_path / "out" / "seeds.csv").exists()


def test_write_reports_includes_plan_table(tmp_path):
    write_reports(_run(0.0), tmp_path)
    assert "Model Architecture" in (tmp_path / "results.md").read_text()
