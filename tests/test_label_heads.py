"""Label-aware top networks: exactness, validity and streaming."""

import itertools
import math

import numpy as np
import pytest
import torch

from lobpc.label_heads import PathHeadDSPN, RegimeDSPN, make_head, path_top_network_valid, tick_fn
from lobpc.models.dspn import TemplateDSPN, check_template_invariance, check_unrolled, template_graph


def _base(f=3, k=2, seed=0):
    torch.manual_seed(seed)
    m = TemplateDSPN(f, k, 2, n_horizons=0, seed=seed)
    with torch.no_grad():
        m.mu.copy_(torch.randn_like(m.mu))
        m.mix_logits.add_(torch.randn_like(m.mix_logits))
        m.trans_logits.copy_(torch.randn(k, k))
        m.init_logits.copy_(torch.randn(k))
    m.assign[0] = torch.tensor([0, 0, 1][:f])
    return m


def _randomise_head(m, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        m.class_logits.copy_(torch.randn(m.class_logits.shape, generator=g))


def _brute_path(m: TemplateDSPN, x, miss, L):
    """p(x_O, z_{T-L+1..T}) by enumerating every state sequence."""
    k, t = m.n_states, x.shape[1]
    with torch.no_grad():
        e = m.emission(x.reshape(-1, x.shape[2]), miss.reshape(-1, x.shape[2])).view(len(x), t, k)
        li, la = m.log_init(), m.log_trans()
        out = torch.full((len(x), k ** L), float("-inf"), dtype=torch.float64)
        for seq in itertools.product(range(k), repeat=t):
            lp = li[seq[0]] + e[:, 0, seq[0]]
            for s in range(1, t):
                lp = lp + la[seq[s - 1], seq[s]] + e[:, s, seq[s]]
            idx = sum(z * k ** (L - 1 - p) for p, z in enumerate(seq[t - L:]))
            out[:, idx] = torch.logaddexp(out[:, idx], lp.double())
    return out


@pytest.mark.parametrize("L", [1, 2, 3])
def test_path_posterior_matches_enumeration(L):
    base = _base(k=2)
    m = PathHeadDSPN.from_base(base, L, n_horizons=2)
    x = torch.randn(3, 4, 3)
    miss = torch.rand(x.shape, generator=torch.Generator().manual_seed(2)) < 0.3
    x = torch.where(miss, torch.nan, x)
    with torch.no_grad():
        logp, post = m.filter(x, miss)
    ref = _brute_path(m, x, miss, L)
    assert torch.allclose(logp.double(), torch.logsumexp(ref, -1), atol=1e-4)
    assert torch.allclose(post.double(), ref - torch.logsumexp(ref, -1, keepdim=True), atol=1e-4)


def test_path_head_with_one_slice_is_the_medium_head():
    base = _base()
    last = make_head("last", base, 2)
    path = make_head("path", base, 2, n_slices=1)
    _randomise_head(last)
    with torch.no_grad():
        path.class_logits.copy_(last.class_logits)
        x = torch.randn(4, 5, 3)
        miss = torch.zeros_like(x, dtype=torch.bool)
        a = last.class_log_prob(last.filter(x, miss)[1])
        b = path.class_log_prob(path.filter(x, miss)[1])
    assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("L", [2, 3])
def test_path_streaming_matches_batch(L):
    m = PathHeadDSPN.from_base(_base(k=3), L, n_horizons=2)
    _randomise_head(m)
    x = torch.randn(2, 7, 3)
    miss = torch.rand(x.shape, generator=torch.Generator().manual_seed(4)) < 0.25
    x = torch.where(miss, torch.nan, x)
    tick = tick_fn(m)
    state = None
    with torch.no_grad():
        for t in range(x.shape[1]):
            state, lc = tick(state, x[:, t], miss[:, t])
            if t + 1 >= L:
                ref = m.class_log_prob(m.filter(x[:, :t + 1], miss[:, :t + 1])[1])
                assert torch.allclose(lc, ref, atol=1e-5), t


def test_path_top_network_is_smooth_and_decomposable():
    for L in (1, 2, 3):
        assert path_top_network_valid(PathHeadDSPN(3, 2, 2, n_slices=L, n_horizons=2))


def _regime_by_hand(m: RegimeDSPN, x, miss):
    """Mixture of R separate DSPNs that share leaves: logsumexp_r (log w_r + log p_r(x))."""
    k = m.n_base
    out = []
    for r in range(m.n_regimes):
        d = TemplateDSPN(m.n_features, k, m.n_comp, n_horizons=0)
        with torch.no_grad():
            for name in ("mu", "raw_sd", "mix_logits", "assign"):
                getattr(d, name).copy_(getattr(m, name))
            d.init_logits.copy_(m.init_logits[r])
            d.trans_logits.copy_(m.trans_logits[r])
            out.append(torch.log_softmax(m.regime_logits, -1)[r] + d.log_prob(x, miss))
    return torch.logsumexp(torch.stack(out), 0)


def test_regime_network_is_a_mixture_of_regime_circuits():
    m = RegimeDSPN.from_base(_base(k=3), n_regimes=3, n_horizons=2, noise=1.0)
    with torch.no_grad():
        m.regime_logits.copy_(torch.randn(3))
    x = torch.randn(4, 6, 3)
    miss = torch.rand(x.shape, generator=torch.Generator().manual_seed(5)) < 0.3
    x = torch.where(miss, torch.nan, x)
    with torch.no_grad():
        assert torch.allclose(m.log_prob(x, miss), _regime_by_hand(m, x, miss), atol=1e-4)
        post = m.filter(x, miss)[1]
        assert torch.allclose(post.exp().sum(-1), torch.ones(4), atol=1e-5)
        assert torch.isfinite(m.class_log_prob(post)).all()
    # the template keeps the five invariance conditions and unrolls into a valid circuit
    assert all(check_template_invariance(*template_graph(m)).values())
    assert check_unrolled(m, 3)


def test_regime_network_marginalises_exactly():
    """With one feature and two slices, log p(x_1) with x_2 missing equals the integral over x_2."""
    torch.manual_seed(0)
    base = TemplateDSPN(1, 2, 2, n_horizons=0, seed=0)
    with torch.no_grad():
        base.mu.copy_(torch.randn_like(base.mu))
    m = RegimeDSPN.from_base(base, 2, n_horizons=1, noise=1.0).double()
    x1 = torch.tensor(0.3, dtype=torch.float64)
    grid = torch.linspace(-12, 12, 20001, dtype=torch.float64)
    xs = torch.stack([x1.expand_as(grid), grid], 1)[:, :, None]
    with torch.no_grad():
        dens = m.log_prob(xs, torch.zeros_like(xs, dtype=torch.bool)).exp()
        integral = torch.trapezoid(dens, grid)
        xm = torch.tensor([[[0.3], [float("nan")]]], dtype=torch.float64)
        marg = m.log_prob(xm, torch.isnan(xm)).exp()[0]
    assert math.isclose(float(integral), float(marg), rel_tol=1e-6)


def test_regime_streaming_and_posterior_mean():
    m = RegimeDSPN.from_base(_base(k=2), n_regimes=2, n_horizons=2, noise=1.0)
    _randomise_head(m)
    x = torch.randn(3, 5, 3)
    miss = torch.rand(x.shape, generator=torch.Generator().manual_seed(6)) < 0.3
    x = torch.where(miss, torch.nan, x)
    tick, state = tick_fn(m), None
    with torch.no_grad():
        for t in range(5):
            state, lc = tick(state, x[:, t], miss[:, t])
        ref = m.class_log_prob(m.filter(x, miss)[1])
        assert torch.allclose(lc, ref, atol=1e-5)
        pm = m.posterior_mean(x, miss)
    assert torch.isfinite(pm).all() and torch.equal(pm[~miss], x[~miss])
    assert m.circuit_size(10) > 0


def test_heads_train_end_to_end():
    from lobpc.models.deep import Batcher

    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3)).astype(np.float32)
    lab = rng.integers(0, 3, size=(400, 2))
    idx = np.arange(9, 400)
    tr = Batcher(x, lab, idx, 10, "cpu", torch.long)
    for kind, kw in (("last", {}), ("path", {"n_slices": 2}), ("regime", {"n_regimes": 2})):
        m = make_head(kind, _base(), 2, **kw)
        m.fit(tr, tr, epochs=2, batch_size=64, lr=0.01, patience=2, log=lambda *a: None)
        assert np.isfinite(m.history[-1]["val_objective"])
