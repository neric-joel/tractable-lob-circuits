import numpy as np
import pytest
import torch
from scipy.stats import laplace, norm

from lobpc.metrics import (empirical_interval_logprob, gaussian_interval_logprob,
                           laplace_interval_logprob, mixture_interval_logprob, mixture_quantile)


def test_interval_logprobs_match_scipy():
    y = np.array([0.0, 0.3, -1.2])
    mu, sd, d = np.array([0.1, 0.0, -1.0]), np.array([1.0, 0.5, 2.0]), 0.05
    ref = np.log(norm.cdf(y + d, mu, sd) - norm.cdf(y - d, mu, sd))
    assert np.allclose(gaussian_interval_logprob(y, mu, sd, d), ref, atol=1e-6)
    w = torch.ones(3, 1)
    got = mixture_interval_logprob(w, torch.as_tensor(mu)[:, None], torch.as_tensor(sd)[:, None],
                                   torch.as_tensor(y), d)
    assert np.allclose(got.numpy(), ref, atol=1e-6)
    ref_l = np.log(laplace.cdf(y + d, mu, sd) - laplace.cdf(y - d, mu, sd))
    assert np.allclose(laplace_interval_logprob(y, mu, sd, d), ref_l, atol=1e-6)


def test_empirical_interval_logprob():
    train = np.array([0.0, 0.0, 0.0, 1.0])
    lp = empirical_interval_logprob(train, np.array([0.0, 1.0, 5.0]), 0.1)
    assert np.exp(lp[0]) > np.exp(lp[1]) > np.exp(lp[2]) > 0


def test_single_gaussian_quantiles():
    w = torch.ones(3, 1)
    mu = torch.tensor([[0.0], [2.0], [-1.0]])
    sd = torch.tensor([[1.0], [0.5], [3.0]])
    med = mixture_quantile(w, mu, sd, 0.5)
    assert torch.allclose(med, mu[:, 0], atol=1e-5)
    q90 = mixture_quantile(w, mu, sd, 0.9)
    assert np.allclose(q90.numpy(), norm.ppf(0.9, mu[:, 0], sd[:, 0]), atol=1e-4)


def test_spike_and_slab_median_is_zero():
    # 75% mass in a narrow spike at 0, 25% in a wide component centred at 3
    w = torch.tensor([[0.75, 0.25]])
    mu = torch.tensor([[0.0, 3.0]])
    sd = torch.tensor([[0.01, 2.0]])
    med = mixture_quantile(w, mu, sd, 0.5)
    assert abs(med.item()) < 0.02
    mean = (w * mu).sum()
    assert mean.item() == pytest.approx(0.75)
