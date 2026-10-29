import numpy as np
import pytest
import torch
from scipy.stats import norm

from lobpc.metrics import mixture_quantile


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
