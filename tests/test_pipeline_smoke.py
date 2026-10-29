"""End-to-end smoke test of the experiment runner on a small synthetic FI-2010-like stream."""

import json

import numpy as np

from lobpc.data import LEVELS, TEST_FILES, TRAIN_FILE
from lobpc.experiment import load_config, run


def _fake_book(n_blocks: int, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    books = []
    for b in range(n_blocks):
        base = 10.0 + 7.0 * b
        mid = base * np.exp(np.cumsum(rng.normal(0, 2e-4, n)))
        tick = 0.01
        lob = np.zeros((n, 4 * LEVELS))
        for lvl in range(LEVELS):
            lob[:, 4 * lvl] = mid + tick * (lvl + 0.5)
            lob[:, 4 * lvl + 2] = mid - tick * (lvl + 0.5)
            lob[:, 4 * lvl + 1] = rng.lognormal(6, 1, n)
            lob[:, 4 * lvl + 3] = rng.lognormal(6, 1, n)
        books.append(lob)
    lob = np.concatenate(books)
    return lob, rng.integers(1, 4, size=(len(lob), 5))


def test_experiment_runs_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    data = tmp_path / "raw"
    data.mkdir()
    for name, blocks in [(TRAIN_FILE, 4), *[(f, 1) for f in TEST_FILES]]:
        lob, labels = _fake_book(blocks, 400, rng)
        np.savez(data / name.replace(".txt", ".lob.npz"), lob=lob, labels=labels)

    cfg = load_config(None)
    cfg.update({"data_dir": str(data), "out_dir": str(tmp_path / "run"), "device": "cpu",
                "regimes": ["clean", "random-20", "burst-20"]})
    cfg["pc"].update({"num_units": 4, "epochs": 2, "batch_size": 256})
    cfg["rnn"].update({"hidden": 8, "epochs": 2, "window": 4})
    rows = run(cfg)

    models = {r["model"] for r in rows}
    assert models == {"Unconditional (training) predictor", "Static PC", "Gaussian Naive Bayes",
                      "Standard GRU", "GRU-GBN"}
    # per regime: reference + PC + 2 strategies x 3 baselines
    assert len(rows) == 3 * (2 + 2 * 3)
    for r in rows:
        assert np.isfinite(r["mae_x1e4"]) and 0.0 <= r["mrec_auc"] <= 1.0
        assert np.isfinite(r["rmse_x1e4"])
        assert np.isfinite(r["nll_y"]) and r["nll_y"] > 0
    pc_rows = [r for r in rows if r["model"] == "Static PC"]
    assert all(np.isfinite(r["logp_xo"]) and np.isfinite(r["nll_y"]) for r in pc_rows)
    assert pc_rows[1]["missing_rate"] > 0.15
    assert pc_rows[0]["feature_missing_rate"] == 0.0  # clean inputs equal the training features
    # a lost best quote also hides the mid return, so more inputs than book entries are unknown
    assert pc_rows[1]["feature_missing_rate"] > pc_rows[1]["missing_rate"]
    out = tmp_path / "run"
    assert (out / "results.md").exists() and (out / "results.csv").exists()
    assert json.loads((out / "summary.json").read_text())["eval_samples"] > 0
