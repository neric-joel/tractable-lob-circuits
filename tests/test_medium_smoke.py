"""End-to-end smoke test of the medium-milestone runner on a small synthetic stream."""

import json

import numpy as np
import torch

from lobpc.data import TEST_FILES, TRAIN_FILE
from lobpc.latency import NumpyDSPNStep
from lobpc.medium import load_config, run
from lobpc.models.dspn import TemplateDSPN

from test_pipeline_smoke import _fake_book


def test_medium_runs_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    data = tmp_path / "raw"
    data.mkdir()
    for name, blocks in [(TRAIN_FILE, 4), *[(f, 1) for f in TEST_FILES]]:
        lob, labels = _fake_book(blocks, 300, rng)
        np.savez(data / name.replace(".txt", ".lob.npz"), lob=lob, labels=labels)
    cfg = load_config(None)
    cfg.update({"data_dir": str(data), "out_dir": str(tmp_path / "run"), "device": "cpu",
                "window": 20, "regimes": ["clean", "random-30", "burst-30"], "eval_stride": 3,
                "max_train_windows": 400, "max_val_windows": 100})
    cfg["dspn"].update({"k_grid": [2, 3], "search_iters": 2, "structure_train_windows": 200,
                        "structure_window": 10, "structure_epochs": 1, "search_epochs": 1,
                        "epochs": 1, "batch_size": 64})
    cfg["deeplob"].update({"epochs": 1, "batch_size": 64})
    cfg["gru"].update({"epochs": 1, "batch_size": 64, "hidden": 8})
    cfg["pwn"]["wein"].update({"k": 2, "depth": 2, "n_reps": 2, "epochs": 2})
    cfg["pwn"]["srnn"].update({"hidden": 8, "epochs": 2, "batch_size": 64, "warmup_epochs": 1})
    cfg["pwn"]["n_ctx_pc"] = 2
    cfg["latency"].update({"ticks": 50, "warmup": 5, "try_compile": False})
    res = run(cfg)
    rows = res["classification"]
    models = {r["model"] for r in rows}
    assert {"DSPN", "DeepLOB", "GRU", "PWN (SRNN-MSE)", "PWN (SRNN-WFLoss)"} <= models
    for r in rows:
        assert 0.0 <= r["macro_f1"] <= 1.0
    dspn = [r for r in rows if r["model"] == "DSPN"]
    assert all(np.isfinite(r["logp_per_tick"]) for r in dspn)
    assert all(res["summary"]["dspn"]["invariance"].values())
    assert all(np.isfinite(r["mse_path"]) for r in res["pwn"])
    out = tmp_path / "run"
    assert (out / "results.md").exists()
    assert json.loads((out / "summary.json").read_text())["latency"]["numpy"]["p50_us"] > 0


def test_numpy_step_matches_torch():
    torch.manual_seed(0)
    m = TemplateDSPN(5, 3, 2, n_horizons=2, seed=0)
    with torch.no_grad():
        m.mu.add_(torch.randn_like(m.mu))
        m.mix_logits.add_(torch.randn_like(m.mix_logits))
    m.assign[1] = torch.tensor([0, 0, 1, 2, 2])
    npm = NumpyDSPNStep(m)
    x = np.random.default_rng(0).normal(size=(6, 5))
    miss = np.random.default_rng(1).random((6, 5)) < 0.3
    post = None
    for t in range(6):
        pc = npm.update(x[t], miss[t])
        with torch.no_grad():
            post, _ = m.step(post, torch.as_tensor(x[t:t + 1], dtype=torch.float32),
                             torch.as_tensor(miss[t:t + 1]))
            ref = m.class_log_prob(post).exp()[0].numpy()
        assert np.allclose(pc, ref, atol=1e-5)
