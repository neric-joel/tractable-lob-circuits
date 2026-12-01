"""Two-phase MAP completion, the anchored book representation and the GPU engine helpers."""

import numpy as np
import torch

from lobpc.completion import (AnchoredBook, SpectralPrior, completion_errors, ffill_window, joint_refine,
                              last_known_mid, linear_interp, local_map, mid_path, valid_starts)
from lobpc.engine import (DSPNStreams, DSPNWindows, WEinSpectra, benchmark_workload, deepen_book, make_wein,
                          relative_features)
from lobpc.masking import Regime, make_mask
from lobpc.models.dspn import TemplateDSPN
from lobpc.stft import STFT

from test_pipeline_smoke import _fake_book


def _book(n=600, blocks=2, seed=0):
    lob, _ = _fake_book(blocks, n, np.random.default_rng(seed))
    seg = np.repeat(np.arange(blocks), n)
    return lob, seg


def test_anchored_windows_do_not_leak_masked_entries():
    lob, seg = _book()
    w = 17
    ok = ~np.isnan(last_known_mid(lob, seg, None))
    st = valid_starts(seg, w, ok, w)
    book = AnchoredBook(w).fit(lob, seg, st)
    clean, obs, m = book.windows(lob, seg, st)
    assert np.array_equal(clean, obs) and not m.any()
    mask = make_mask(Regime("burst", 0.5), len(lob), 40, 3, 5.0, "level")
    km = ~np.isnan(last_known_mid(lob, seg, mask))
    st2 = valid_starts(seg, w, km, w)
    clean, obs, m = book.windows(lob, seg, st2, mask)
    assert np.isnan(obs[m]).all() and np.array_equal(obs[~m], clean[~m])
    # the anchor of each window is the mid known from the masked feed at its first snapshot
    anchor = last_known_mid(lob, seg, mask)[st2]
    raw = book.raw_windows(lob, st2, anchor)
    assert np.allclose(book.transform(raw), clean, atol=1e-5)
    assert np.allclose(book.to_bps(clean), raw, atol=1e-3)


def _dspn(f=40, k=3, seed=0):
    torch.manual_seed(seed)
    m = TemplateDSPN(f, k, 2, n_horizons=0, seed=seed)
    with torch.no_grad():
        m.mu.copy_(torch.randn(k, 2, f))
        m.mix_logits.add_(torch.randn_like(m.mix_logits))
    m.assign[0] = torch.arange(f) // 4  # blocks of four variables
    return m


def test_local_map_fills_only_missing_entries():
    m = _dspn(f=8)
    x = torch.randn(5, 6, 8)
    full = local_map(m, x)
    assert torch.equal(full, x)
    xm = x.clone()
    xm[torch.rand(xm.shape, generator=torch.Generator().manual_seed(0)) < 0.4] = float("nan")
    out = local_map(m, xm)
    miss = torch.isnan(xm)
    assert torch.isfinite(out).all()
    assert torch.equal(out[~miss], x[~miss])
    # each filled value is the mean of some component of some node
    cands = m.mu.detach().reshape(-1, 8)
    for b, s, f in miss.nonzero()[:20]:
        assert torch.isclose(cands[:, f], out[b, s, f]).any()


def test_joint_refine_raises_the_likelihood_and_keeps_observations():
    m = _dspn(f=8)
    x = torch.randn(4, 10, 8)
    x[torch.rand(x.shape, generator=torch.Generator().manual_seed(1)) < 0.5] = float("nan")
    init = torch.nan_to_num(x)  # a poor start: the training mean
    out = joint_refine(m, x, init, steps=60, lr=0.1)
    none = torch.zeros_like(x, dtype=torch.bool)
    with torch.no_grad():
        assert (m.log_prob(out, none) >= m.log_prob(init, none) - 1e-4).all()
        assert float(m.log_prob(out, none).mean()) > float(m.log_prob(init, none).mean()) + 1.0
    obs = ~torch.isnan(x)
    assert torch.equal(out[obs], x[obs])
    assert all(p.requires_grad for p in m.parameters())
    # each window keeps its best iterate, so a huge step size can never end below the start
    wild = joint_refine(m, x, out, steps=5, lr=50.0)
    with torch.no_grad():
        assert (m.log_prob(wild, none) >= m.log_prob(out, none) - 1e-5).all()


def test_spectral_prior_is_differentiable_in_the_book():
    lob, seg = _book(n=800)
    w = 17  # 16 returns -> 3 frames of 8 with stride 4
    st = valid_starts(seg, w, ~np.isnan(last_known_mid(lob, seg, None)), 3)
    book = AnchoredBook(w).fit(lob, seg, st)
    clean, _, _ = book.windows(lob, seg, st)
    z = torch.as_tensor(clean)
    prior = SpectralPrior(book, STFT(8, 4, 0.4), {"k": 2, "depth": 2, "n_reps": 2, "epochs": 2, "batch_size": 64,
                                                   "step": 0.1, "patience": 1, "min_var": 1e-2, "max_var": 25.0})
    prior.fit(z[:200], z[200:260], log=lambda *a: None)
    assert prior.wein.n_vars == 3 * 5
    zz = z[:8].clone().requires_grad_(True)
    lp = prior.log_prob(zz)
    assert torch.isfinite(lp).all()
    g, = torch.autograd.grad(lp.sum(), zz)
    assert g[..., [0, 2]].abs().sum() > 0  # only the best prices drive the mid path
    assert g[..., 4:].abs().sum() == 0
    mp = mid_path(z[:2], book)
    raw = book.to_bps(clean[:2])
    assert np.allclose(mp.numpy(), 0.5 * (raw[..., 0] + raw[..., 2]), atol=1e-3)


def test_baselines_and_errors():
    x = np.tile(np.arange(10, dtype=np.float32)[None, :, None], (2, 1, 40))
    obs = x.copy()
    obs[:, 3:6] = np.nan
    assert np.allclose(linear_interp(obs), x)
    ff = ffill_window(obs)
    assert np.allclose(ff[:, 3:6], 2.0)
    lob, seg = _book()
    book = AnchoredBook(10).fit(lob, seg, np.arange(0, 500, 10))
    err = completion_errors(x, x, np.isnan(obs), book)
    assert err["price_rmse"] == 0 and err["mid_rmse"] == 0 and err["volume_n"] > 0


def test_deep_book_and_engine_on_cpu():
    lob, _ = _book(n=300, blocks=1)
    assert np.array_equal(deepen_book(lob, 10), lob)
    deep = deepen_book(lob, 50, seed=1)
    assert deep.shape == (300, 200)
    asks, bids = deep[:, 0::4], deep[:, 2::4]
    assert (np.diff(asks, axis=1) > 0).all() and (np.diff(bids, axis=1) < 0).all()
    x = relative_features(deep)
    assert x.shape == (300, 201) and np.isfinite(x).all()
    dev = torch.device("cpu")
    m = TemplateDSPN(201, 4, 2, n_horizons=0)
    m.init_from_data(x)
    xw = torch.as_tensor(x[:100].reshape(5, 20, 201))
    miss = torch.rand(xw.shape) < 0.3
    r = benchmark_workload("dspn", DSPNWindows(m), (torch.where(miss, torch.nan, xw), miss), xw.numel() * 4,
                           dev=dev, reps=2, warmup=1, try_compile=False, log=lambda *a: None)
    assert r["eager"]["gb_per_s"] > 0 and r["max_rel_err_fp32"] < 1e-4
    post = torch.log_softmax(torch.randn(7, 4), -1)
    r = benchmark_workload("streams", DSPNStreams(m), (post, xw[0, :7], miss[0, :7]), 7 * 201 * 4, dev=dev,
                           reps=2, warmup=1, try_compile=False, log=lambda *a: None)
    assert r["best_mode"] == "eager"
    stft = STFT(8, 4, 0.4)
    wein = make_wein(201, 16, stft, {"k": 2, "depth": 3, "n_reps": 2})
    ws = WEinSpectra(wein, stft)
    xs = torch.as_tensor(x[:64].reshape(4, 16, 201))
    lp = ws(xs)
    ref = wein.log_prob(stft(xs.transpose(1, 2)).flatten(1, 3))
    assert torch.allclose(lp, ref)
