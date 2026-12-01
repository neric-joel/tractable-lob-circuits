"""Online EM, structure edits and drift detection for the template DSPN."""

import numpy as np
import torch

from lobpc.models.dspn import TemplateDSPN, check_template_invariance, check_unrolled, template_graph
from lobpc.online import (OnlineEM, OnlineStructure, PageHinkley, WindowedRefit, batch_em, chunk_conditions,
                          convert_stats, e_step, mean_se, node_flow, resize_states, tile_windows)


def _model(f=4, k=3, c=2, seed=0, spread=2.0):
    torch.manual_seed(seed)
    m = TemplateDSPN(f, k, c, n_horizons=0, seed=seed)
    with torch.no_grad():
        m.mu.copy_(spread * torch.randn(k, c, f))
        m.mix_logits.add_(torch.randn_like(m.mix_logits))
        m.trans_logits.copy_(torch.randn(k, k))
    m.assign[1] = torch.tensor([0, 0, 1, 1] + list(range(2, f - 2)))  # node 1: two 2-variable blocks
    return m


def _sample(m: TemplateDSPN, n: int, t: int, seed=0, shift=0.0) -> torch.Tensor:
    """Ancestral samples from the DSPN (naive-Bayes blocks share their component)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        pi, a = m.log_init().exp(), m.log_trans().exp()
        mix, sd = m.log_mix().exp(), m.sd()
        out = torch.empty(n, t, m.n_features)
        for i in range(n):
            z = int(torch.multinomial(pi, 1, generator=g))
            for s in range(t):
                if s:
                    z = int(torch.multinomial(a[z], 1, generator=g))
                for blk in m.blocks(z):
                    c = int(torch.multinomial(mix[z, blk[0]], 1, generator=g))
                    for f in blk:
                        out[i, s, f] = m.mu[z, c, f] + shift + sd[z, c, f] * torch.randn(1, generator=g)
    return out


def test_e_step_matches_autograd_counts():
    m = _model()
    x = _sample(m, 6, 5)
    x[0, 1, 2] = float("nan")
    x[3, :, 0] = float("nan")
    st, logp = e_step(m, x)
    # transition counts are A * dlogP/dA: differentiate the forward pass w.r.t. log A
    miss = torch.isnan(x)
    e = m.emission(x.reshape(-1, 4), miss.reshape(-1, 4)).view(6, 5, -1).detach()
    log_a = m.log_trans().detach().clone().requires_grad_(True)
    log_e = e.clone().requires_grad_(True)
    alpha = m.log_init().detach() + log_e[:, 0]
    for s in range(1, 5):
        alpha = log_e[:, s] + torch.logsumexp(alpha[:, :, None] + log_a, 1)
    lp = torch.logsumexp(alpha, -1)
    assert torch.allclose(lp, logp, atol=1e-5)
    g_a, g_e = torch.autograd.grad(lp.sum(), [log_a, log_e])
    assert torch.allclose(st.trans, g_a / 6, atol=1e-5)
    assert torch.allclose(st.init, g_e[:, 0].sum(0) / 6, atol=1e-5)
    # bookkeeping identities
    assert torch.isclose(st.trans.sum(), torch.tensor(4.0), atol=1e-4)
    assert torch.isclose(st.init.sum(), torch.tensor(1.0), atol=1e-5)


def test_batch_em_is_monotone_with_missing_data():
    truth = _model(seed=1)
    x = _sample(truth, 40, 8, seed=2)
    x[torch.rand(x.shape, generator=torch.Generator().manual_seed(3)) < 0.2] = float("nan")
    m = _model(seed=5, spread=1.0)
    lls = []
    for _ in range(8):
        lls.append(float(e_step(m, x)[1].mean()))
        batch_em(m, x, iters=1, prior=1e-6)
    lls.append(float(e_step(m, x)[1].mean()))
    assert all(b >= a - 1e-3 for a, b in zip(lls, lls[1:])), lls
    assert lls[-1] > lls[0] + 1.0


def test_split_without_shift_preserves_the_distribution():
    m = _model()
    x = _sample(m, 5, 6)
    x[1, 2, :2] = float("nan")
    big = resize_states(m, [0, 1, 2], clone=1)
    assert big.n_states == 4
    with torch.no_grad():
        assert torch.allclose(m.log_prob(x, torch.isnan(x)), big.log_prob(x, torch.isnan(x)), atol=1e-5)
    small = resize_states(m, [0, 2])
    assert small.n_states == 2
    assert torch.allclose(small.log_trans().exp().sum(-1), torch.ones(2), atol=1e-6)
    for model in (big, small):
        assert all(check_template_invariance(*template_graph(model)).values())
        assert check_unrolled(model, 3)


def test_m_step_recovers_a_shifted_mean():
    m = _model(seed=2)
    x = _sample(m, 60, 6, seed=4, shift=1.5)
    before = float(e_step(m, x)[1].mean())
    batch_em(m, x, iters=6)
    assert float(e_step(m, x)[1].mean()) > before + 2.0


def test_online_em_tracks_a_regime_shift():
    m = _model(seed=3)
    init = _sample(m, 30, 6, seed=1)
    shifted = _sample(m, 200, 6, seed=2, shift=2.0)
    learner = OnlineEM(m, init, eta=0.2)
    gains = []
    for q in range(10):
        w = shifted[q * 20:(q + 1) * 20]
        with torch.no_grad():
            gains.append(float(learner.model.log_prob(w, torch.isnan(w)).mean() - m.log_prob(w, torch.isnan(w)).mean()))
        learner.update(w)
    assert gains[0] == 0.0 or abs(gains[0]) < 1e-4
    assert np.mean(gains[3:]) > 1.0


def test_online_structure_keeps_the_template_valid():
    m = _model(f=6, k=3, seed=4)
    stream = torch.cat([_sample(m, 60, 5, seed=1), _sample(m, 60, 5, seed=2, shift=2.5)])
    corr = np.corrcoef(stream.reshape(-1, 6).numpy().T)
    learner = OnlineStructure(m, stream[:20], eta=0.1, k_min=2, k_max=6, edit_every=2, buffer_chunks=4,
                              refine_iters=2, corr=corr, seed=0)
    for q in range(12):
        w = stream[q * 10:(q + 1) * 10]
        with torch.no_grad():
            ll = float(learner.model.log_prob(w, torch.isnan(w)).mean()) / 5
        learner.update(w, alarm=learner.observe_score(ll))
    assert learner.log, "no edit round ran"
    assert all(check_template_invariance(*template_graph(learner.model)).values())
    assert check_unrolled(learner.model, 4)
    assert 2 <= learner.model.n_states <= 6
    flow = node_flow(learner.stats)
    assert torch.isclose(flow.sum(), torch.tensor(1.0), atol=1e-5)


def test_windowed_refit_and_page_hinkley():
    m = _model(seed=6)
    x = _sample(m, 40, 5)
    r = WindowedRefit(m, refit_every=2, buffer_chunks=2, iters=2)
    for q in range(4):
        r.update(x[q * 10:(q + 1) * 10])
    assert len(r.seconds) == 2
    rng = np.random.default_rng(0)
    ph = PageHinkley(delta=0.01, threshold=1.0, burn_in=5)
    assert not any(ph.update(v) for v in rng.normal(0, 0.05, 200))
    ph = PageHinkley(delta=0.01, threshold=1.0, burn_in=5)
    alarms = [ph.update(v) for v in np.r_[rng.normal(0, 0.05, 20), rng.normal(-1.0, 0.05, 10)]]
    assert any(alarms[20:]) and not any(alarms[:20])


def test_tiling_and_conditions():
    seg = np.r_[np.zeros(23, int), np.ones(17, int)]
    st = tile_windows(seg, 5)
    assert list(st) == [0, 5, 10, 15, 23, 28, 33]
    rng = np.random.default_rng(0)
    lob = np.zeros((40, 40))
    mid = 10 * np.exp(np.cumsum(rng.normal(0, 1e-4, 40)))
    for lvl in range(10):
        lob[:, 4 * lvl], lob[:, 4 * lvl + 2] = mid + 0.01 * (lvl + 1), mid - 0.01 * (lvl + 1)
        lob[:, 4 * lvl + 1] = lob[:, 4 * lvl + 3] = 100.0
    rows, ref = chunk_conditions(lob, seg, st, 5, 2)
    assert len(rows) == 3 and {"vol_hi", "spread_hi", "depth_lo"} <= set(ref)
    assert rows[2]["condition"] == "after stock switch"


def test_converted_statistics_match_the_split_model():
    m = _model(seed=7)
    x = _sample(m, 30, 6, seed=3)
    st, _ = e_step(m, x)
    big = resize_states(m, [0, 1, 2], clone=2)
    st_big, _ = e_step(big, x)
    conv = convert_stats(st, [0, 1, 2], clone=2)
    # an exact copy splits every expected count of the parent evenly between the two copies
    for a, b in zip(conv.astuple(), st_big.astuple()):
        assert torch.allclose(a, b, atol=1e-4)
    small = convert_stats(st, [0, 2])
    assert small.trans.shape == (2, 2) and small.s0.shape[0] == 2


def test_batch_means_standard_error():
    rng = np.random.default_rng(0)
    v = rng.normal(1.0, 1.0, 100)
    m, se = mean_se(v, block=5)
    assert abs(m - v.mean()) < 1e-12 and 0.05 < se < 0.25
    assert np.isnan(mean_se(v[:7], block=5)[1])
