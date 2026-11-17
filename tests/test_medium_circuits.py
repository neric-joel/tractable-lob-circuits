"""Exactness and invariance tests for the medium milestone: STFT, template DSPN, WEin, PWN."""

import copy

import numpy as np
import pytest
import torch

from lobpc.models.dspn import (TemplateDSPN, apply_partition, check_template_invariance,
                               check_unrolled, get_partition, template_graph)
from lobpc.models.wein import WEin
from lobpc.pwn import LLRS, WhittleLayout, frame_cwll, smoothed_from_path, wf_loss, wf_weights
from lobpc.stft import STFT, real_bins



@pytest.fixture(autouse=True)
def _float64():
    """Exactness checks run in double precision; restore the default afterwards."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


# ------------------------------------------------------------------------ STFT
@pytest.mark.parametrize("length,tw,stride", [(100, 8, 4), (16, 8, 4), (24, 6, 3)])
def test_stft_inverse_is_exact(length, tw, stride):
    s = STFT(tw, stride)
    x = torch.randn(3, 2, length)
    d = s(x)
    assert d.shape == (3, 2, (length - tw) // stride + 1, tw // 2 + 1, 2)
    assert torch.allclose(s.inverse(d), x, atol=1e-10)
    # DC and Nyquist coefficients are real
    assert torch.allclose(d[..., real_bins(tw), 1], torch.zeros(()), atol=1e-10)


def test_llrs_step_mapping_covers_every_step():
    s = STFT(8, 4)
    tau, w = s.step_weight(16)
    assert len(tau) == 16 and set(tau) == {0, 1, 2}
    assert all(0 < v <= 1 for v in w)


# ------------------------------------------------------------------------ DSPN
def _dspn(k=3, c=2, f=4, h=2, seed=0):
    m = TemplateDSPN(f, k, c, n_horizons=h, seed=seed)
    with torch.no_grad():  # distinct components so the test is not trivially factorised
        m.mu.add_(0.5 * torch.randn_like(m.mu))
        m.raw_sd.add_(0.3 * torch.randn_like(m.raw_sd))
        m.mix_logits.add_(torch.randn_like(m.mix_logits))
    return m


def test_dspn_marginalising_everything_gives_one():
    m = _dspn()
    x = torch.randn(5, 7, 4)
    miss = torch.ones_like(x, dtype=torch.bool)
    assert torch.allclose(m.log_prob(x, miss), torch.zeros(5), atol=1e-10)


def test_dspn_missing_leaf_equals_numerical_integral():
    m = _dspn(f=2)
    apply_partition(m, 0, [[0, 1]], np.random.default_rng(0))  # a joint NB block on node 0
    x = torch.randn(1, 3, 2)
    miss = torch.zeros_like(x, dtype=torch.bool)
    miss[0, 1, 1] = True
    exact = m.log_prob(x, miss)
    grid = torch.linspace(-12, 12, 6001)
    xs = x.repeat(len(grid), 1, 1)
    xs[:, 1, 1] = grid
    lp = m.log_prob(xs, torch.zeros_like(xs, dtype=torch.bool))
    num = torch.logsumexp(lp, 0) + torch.log(grid[1] - grid[0])
    assert torch.allclose(exact, num, atol=1e-6)


def test_dspn_incremental_step_matches_unrolled_filter():
    m = _dspn()
    x = torch.randn(4, 6, 4)
    miss = torch.rand(4, 6, 4) < 0.3
    logp, post = m.filter(x, miss)
    lp_sum, p = 0.0, None
    for s in range(6):
        p, lp = m.step(p, x[:, s], miss[:, s])
        lp_sum = lp_sum + lp
    assert torch.allclose(logp, lp_sum, atol=1e-10) and torch.allclose(post, p, atol=1e-10)


def test_dspn_class_posterior_and_posterior_mean():
    m = _dspn()
    x = torch.randn(4, 5, 4)
    miss = torch.rand(4, 5, 4) < 0.4
    _, post = m.filter(x, miss)
    pc = m.class_log_prob(post).exp()
    assert torch.allclose(pc.sum(-1), torch.ones(4, 2))
    xm = m.posterior_mean(x, miss)
    assert torch.equal(xm[~miss], x[~miss])
    assert torch.isfinite(xm).all()
    gamma = m.smooth(x, miss).exp()
    assert torch.allclose(gamma.sum(-1), torch.ones(4, 5))


def test_template_invariance_holds_and_detects_violations():
    m = _dspn(k=3, f=5)
    rng = np.random.default_rng(1)
    for j in range(3):  # several structure-search moves keep the invariance
        apply_partition(m, j, get_partition(m.blocks(j), np.eye(5) + 0.5, rng), rng)
    checks = check_template_invariance(*template_graph(m))
    assert all(checks.values()), checks
    for t in (1, 2, 4):
        assert check_unrolled(m, t)
    # break decomposability: a node's product reuses a slice variable twice
    inputs, outputs, nodes, sv = template_graph(m)
    prod = outputs[0].children[0]
    prod.children.append(copy.copy(prod.children[1]))
    assert not check_template_invariance(inputs, outputs, nodes, sv)["5_complete_and_decomposable"]
    # break condition 1: an input interface node that covers a slice variable
    inputs, outputs, nodes, sv = template_graph(m)
    inputs[0].scope = inputs[0].scope | {("x", 0)}
    assert not check_template_invariance(inputs, outputs, nodes, sv)["1_inputs_exclude_slice_vars"]


def test_partition_moves_preserve_unchanged_blocks():
    m = _dspn(k=2, f=6)
    rng = np.random.default_rng(0)
    apply_partition(m, 0, [[0, 1], [2], [3], [4], [5]], rng)
    x = torch.randn(3, 4, 6)
    miss = torch.zeros_like(x, dtype=torch.bool)
    before = m.log_prob(x, miss)
    blocks = m.blocks(0)
    assert sorted(map(tuple, blocks)) == [(0, 1), (2,), (3,), (4,), (5,)]
    # a move on node 1 leaves node 0 untouched and keeps a valid density
    apply_partition(m, 1, [[0], [1], [2, 3, 4, 5]], rng)
    assert m.blocks(0) == blocks
    after = m.log_prob(x, miss)
    assert torch.isfinite(after).all() and not torch.allclose(before, after)
    assert torch.allclose(m.log_prob(x, torch.ones_like(miss)), torch.zeros(3), atol=1e-10)


# ------------------------------------------------------------------------ WEin
def _wein(v=8, seed=0):
    real = torch.zeros(v, dtype=torch.bool)
    real[0] = True
    pc = WEin(v, real, k=3, depth=2, n_reps=2, seed=seed)
    d = torch.randn(200, v, 2)
    d[:, real, 1] = 0.0
    pc.init_from_data(d)
    return pc, d


def test_wein_marginalising_everything_gives_one():
    pc, d = _wein()
    miss = torch.ones(5, 8, dtype=torch.bool)
    assert torch.allclose(pc.log_prob(d[:5], miss), torch.zeros(5), atol=1e-8)


def test_wein_missing_complex_variable_equals_numerical_integral():
    pc, d = _wein()
    x = d[:1].clone()
    miss = torch.zeros(1, 8, dtype=torch.bool)
    miss[0, 3] = True
    exact = pc.log_prob(x, miss)
    g = torch.linspace(-14, 14, 701)
    re, im = torch.meshgrid(g, g, indexing="ij")
    xs = x.repeat(re.numel(), 1, 1)
    xs[:, 3, 0], xs[:, 3, 1] = re.flatten(), im.flatten()
    lp = pc.log_prob(xs)
    num = torch.logsumexp(lp, 0) + 2 * torch.log(g[1] - g[0])
    assert torch.allclose(exact, num, atol=1e-4)


def test_wein_em_improves_likelihood_and_keeps_cholesky_valid():
    torch.manual_seed(0)
    real = torch.zeros(8, dtype=torch.bool)
    pc = WEin(8, real, k=4, depth=2, n_reps=3, seed=0)
    a = torch.randn(8, 2, 2) * 0.5
    z = torch.randn(2000, 8, 2)
    d = torch.einsum("vij,bvj->bvi", a, z) + torch.linspace(-2, 2, 8)[None, :, None]
    d[:1000] += 1.5  # two clusters
    pc.init_from_data(d)
    ll0 = pc.mean_log_prob(d)
    for _ in range(30):
        pc.em_step(d, 0.3)
    assert pc.mean_log_prob(d) > ll0 + 0.5
    assert (pc.chol[..., 0, 0] > 0).all() and (pc.chol[..., 1, 1] > 0).all()
    assert torch.allclose(pc.chol[..., 0, 1], torch.zeros(())), "G must stay lower-triangular"


# ------------------------------------------------------------------------- PWN
def test_wfloss_weights_follow_the_guide_equation():
    l = torch.tensor([-1.0, -2.0, -10.0, -3.0])
    raw = wf_weights(l, rescale=False)
    lnorm = (l - l.max()) / (l - l.max()).mean()
    assert torch.allclose(raw, lnorm.max() - lnorm)
    assert raw.argmax() == 0 and raw[2] == 0  # most plausible weighted most, least plausible 0
    se = torch.tensor([1.0, 1.0, 100.0, 1.0])
    assert wf_loss(se, l) < se.mean()  # the implausible outlier barely counts
    assert torch.allclose(wf_weights(l).mean(), torch.tensor(1.0))


def test_llrs_on_training_pairs_lies_in_unit_interval():
    s = STFT(8, 4)
    layout = WhittleLayout(s, n_ctx_pc=2, n_out=3)
    pc = WEin(layout.n_vars, layout.real_vars, k=3, depth=2, n_reps=2, seed=0)
    sig = torch.randn(300, 28)
    ctx, fut = s(sig[:, :12]), s(sig[:, 12:])
    pc.init_from_data(layout.assemble(ctx, fut))
    fc = frame_cwll(pc, layout, ctx, fut).numpy()
    score = LLRS(s, 16).fit(fc)
    tr = score.steps(fc)
    assert tr.shape == (300, 16) and tr.min() >= 0 and tr.max() <= 1 + 1e-9


def test_smoothed_targets_from_returns():
    r = np.array([[10.0, -10.0, 0.0]])  # bps
    y = smoothed_from_path(r, (1, 3))
    m1 = np.exp(1e-3)
    assert np.allclose(y[0, 0], m1 - 1) and np.allclose(y[0, 1], (m1 + 1 + 1) / 3 - 1)
