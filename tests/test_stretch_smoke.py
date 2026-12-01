"""End-to-end smoke tests of the three stretch studies on a small synthetic stream."""

import json

import numpy as np
import pytest

from lobpc.data import TEST_FILES, TRAIN_FILE
from lobpc.stretch import load_config, run_completion, run_online, run_scaling

from test_pipeline_smoke import _fake_book


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    rng = np.random.default_rng(0)
    d = tmp_path_factory.mktemp("raw")
    for name, blocks in [(TRAIN_FILE, 4), *[(f, 2) for f in TEST_FILES]]:
        lob, labels = _fake_book(blocks, 500, rng)
        np.savez(d / name.replace(".txt", ".lob.npz"), lob=lob, labels=labels)
    return d


def _cfg(data, out):
    cfg = load_config(None)
    cfg.update({"data_dir": str(data), "out_dir": str(out), "device": "cpu"})
    cfg["dspn"].update({"k_grid": [2, 3], "search_iters": 1, "train_windows": 300, "val_windows": 60,
                        "epochs": 1, "search_epochs": 1, "batch_size": 64})
    return cfg


def test_online_study(data, tmp_path):
    cfg = _cfg(data, tmp_path / "online")
    cfg["online"].update({"window": 10, "chunk": 4, "init_windows": 8, "etas": [0.05, 0.2],
                          "regimes": ["clean", "burst-30"]})
    cfg["online"]["structure"].update({"edit_every": 3, "buffer_chunks": 4, "refine_iters": 1, "k_max": 5})
    cfg["online"]["refit"].update({"every": 3, "buffer_chunks": 3, "iters": 2})
    s = run_online(cfg)
    res = s["results"]["clean"]
    assert {"static", "online structure", "windowed refit"} <= set(res)
    assert any(k.startswith("online EM") for k in res)
    for r in res.values():
        assert np.isfinite(r["ll_per_tick"]).all() and len(r["ll_per_tick"]) == s["n_chunks"]
    assert res["online structure"]["final_valid"]
    assert (tmp_path / "online" / "online.md").read_text().startswith("# Online adaptation")
    json.loads((tmp_path / "online" / "online.json").read_text())


def test_completion_study(data, tmp_path):
    cfg = _cfg(data, tmp_path / "completion")
    cfg["completion"].update({"window": 17, "regimes": ["burst-50", "random-50"], "max_test_windows": 40,
                              "max_val_windows": 20, "lambdas": [0.0, 1.0], "steps": 5, "train_stride": 4})
    cfg["completion"]["wein"].update({"k": 2, "depth": 2, "n_reps": 2, "epochs": 1})
    s = run_completion(cfg)
    methods = {r["method"] for r in s["rows"]}
    assert {"mean imputation", "forward fill", "linear interpolation", "DSPN smoothed conditional mean",
            "two-phase: phase 1 (local MAP)", "two-phase: phase 1 + 2 (DSPN)"} <= methods
    assert any("WEin" in m for m in methods)
    for r in s["rows"]:
        assert np.isfinite(r["price_rmse"]) and np.isfinite(r["volume_rmse"]) and r["missing_rate"] > 0.3
    assert (tmp_path / "completion" / "completion.md").exists()


def test_scaling_study(data, tmp_path):
    cfg = _cfg(data, tmp_path / "scaling")
    cfg["scaling"].update({"levels": [10, 20], "dspn_k": 4, "dspn_window": 20, "dspn_batch": 8,
                           "wein_window": 16, "wein_batch": 4, "stream_batch": 16, "reps": 2, "warmup": 1,
                           "try_compile": False, "wein": {"k": 2, "depth": 3, "n_reps": 2}})
    s = run_scaling(cfg)
    kinds = {(r["kind"], r["levels"]) for r in s["rows"]}
    assert ("WEin spectra", 20) in kinds and ("DSPN windows", 10) in kinds
    for r in s["rows"]:
        assert r["best_gb_per_s"] > 0 and r["max_rel_err_fp32"] < 1e-3
    assert "GB/s" in (tmp_path / "scaling" / "scaling.md").read_text()


def test_labels_study_and_aggregate(data, tmp_path):
    from lobpc.stretch import aggregate_labels, run_labels

    runs = []
    for seed in (0, 1):
        cfg = _cfg(data, tmp_path / f"labels-s{seed}")
        cfg["seed"] = seed
        lc = cfg["labels"]
        lc.update({"window": 12, "future_margin": 2, "eval_stride": 3, "max_train_windows": 300,
                   "max_val_windows": 80, "regimes": ["clean", "random-30", "burst-30"]})
        lc["structure"].update({"k_grid": [2, 3], "search_iters": 1, "structure_train_windows": 200,
                                "structure_window": 8, "structure_epochs": 1, "search_epochs": 1, "batch_size": 64})
        lc["fit"].update({"epochs": 1, "batch_size": 64})
        lc["heads"] = [{"name": "last", "kind": "last"}, {"name": "path L=2", "kind": "path", "n_slices": 2},
                       {"name": "regime R=2", "kind": "regime", "n_regimes": 2}]
        lc["latency"].update({"ticks": 30, "warmup": 5, "try_compile": False})
        s = run_labels(cfg)
        runs.append(tmp_path / f"labels-s{seed}")
        assert {r["head"] for r in s["rows"]} == {"last", "path L=2", "regime R=2"}
        assert all(0 <= r["macro_f1"] <= 1 and np.isfinite(r["class_ll"]) for r in s["rows"])
        assert all(h["valid_circuit"] for h in s["heads"].values())
        assert s["latency"]["path L=2"]["eager"]["p99_us"] > 0
    aggregate_labels([str(r) for r in runs], str(tmp_path / "agg"))
    text = (tmp_path / "agg" / "labels.md").read_text(encoding="utf-8")
    assert "mean ± sd over 2 seeds" in text and "regime R=2" in text
