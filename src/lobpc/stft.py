"""Differentiable short-time Fourier transform with a Gaussian window, and its inverse.

Frames start every ``stride`` snapshots and span ``tw`` snapshots. Frame tau of a signal x
holds the DFT of the windowed segment::

    X_k^tau = sum_{n=0}^{tw-1} w(n) x_{S tau + n} exp(-i 2 pi k n / tw),   k = 0..tw/2

with the Gaussian window w(n) = exp(-1/2 ((n - tw/2) / (sigma tw/2))^2). The inverse is
the weighted overlap-add (least-squares) synthesis

    x_t = sum_tau w(t - S tau) IDFT(X^tau)(t - S tau) / sum_tau w(t - S tau)^2,

which recovers x exactly wherever at least one frame covers t (a Gaussian window is never
zero, so every covered sample has a positive denominator).

Each complex coefficient is stored as the pair d_k = [Re X_k, Im X_k] in R^2. For the DC
bin (and the Nyquist bin when ``tw`` is even) the imaginary part is identically zero; such
bins are flagged by :func:`real_bins` so that the Whittle circuit models only their real part.
"""

from __future__ import annotations

import math

import torch


def gaussian_window(tw: int, sigma: float = 0.4, dtype=torch.float32, device=None) -> torch.Tensor:
    n = torch.arange(tw, dtype=dtype, device=device)
    half = tw / 2.0
    return torch.exp(-0.5 * ((n - half) / (sigma * half)) ** 2)


def n_frames(length: int, tw: int, stride: int) -> int:
    if length < tw or (length - tw) % stride:
        raise ValueError(f"length {length} does not tile into frames of {tw} with stride {stride}")
    return (length - tw) // stride + 1


def n_bins(tw: int) -> int:
    return tw // 2 + 1


def real_bins(tw: int) -> torch.Tensor:
    """Boolean (n_bins,): True for bins whose coefficient is always real (DC, Nyquist)."""
    out = torch.zeros(n_bins(tw), dtype=torch.bool)
    out[0] = True
    if tw % 2 == 0:
        out[-1] = True
    return out


class STFT:
    """Gaussian-window STFT of length-``length`` signals along the last axis."""

    def __init__(self, tw: int = 8, stride: int = 4, sigma: float = 0.4):
        self.tw, self.stride, self.sigma = tw, stride, sigma
        self.n_bins = n_bins(tw)

    def window(self, like: torch.Tensor) -> torch.Tensor:
        return gaussian_window(self.tw, self.sigma, dtype=like.dtype, device=like.device)

    def frames(self, x: torch.Tensor) -> torch.Tensor:
        """(..., L) -> (..., n_frames, tw) segments (not windowed)."""
        n_frames(x.shape[-1], self.tw, self.stride)  # validates the tiling
        return x.unfold(-1, self.tw, self.stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(..., L) real -> (..., n_frames, n_bins, 2) with [Re, Im] in the last axis."""
        seg = self.frames(x) * self.window(x)
        spec = torch.fft.rfft(seg, dim=-1)
        return torch.stack([spec.real, spec.imag], -1)

    __call__ = forward

    def inverse(self, d: torch.Tensor, length: int | None = None) -> torch.Tensor:
        """(..., n_frames, n_bins, 2) -> (..., L) by weighted overlap-add."""
        nf = d.shape[-3]
        length = length or (nf - 1) * self.stride + self.tw
        if (length - self.tw) // self.stride + 1 != nf:
            raise ValueError("length does not match the number of frames")
        spec = torch.complex(d[..., 0], d[..., 1])
        seg = torch.fft.irfft(spec, n=self.tw, dim=-1)  # (..., nf, tw)
        w = self.window(seg)
        lead = seg.shape[:-2]
        num = seg.new_zeros(*lead, length)
        den = seg.new_zeros(length)
        for tau in range(nf):
            s = tau * self.stride
            num[..., s:s + self.tw] = num[..., s:s + self.tw] + w * seg[..., tau, :]
            den[s:s + self.tw] = den[s:s + self.tw] + w * w
        return num / den

    def frames_covering(self, length: int) -> list[list[int]]:
        """For every sample t of a length-``length`` signal, the frames that contain it."""
        nf = n_frames(length, self.tw, self.stride)
        return [[tau for tau in range(nf) if tau * self.stride <= t < tau * self.stride + self.tw]
                for t in range(length)]

    def step_weight(self, length: int) -> tuple[list[int], list[float]]:
        """For each sample t: the frame whose window peaks closest to t, and w(n) there.

        Used by the LLRS, which scores time step n through one frame's likelihood.
        """
        w = gaussian_window(self.tw, self.sigma, dtype=torch.float64)
        centre = self.tw / 2.0
        best_tau, weight = [], []
        for t, taus in enumerate(self.frames_covering(length)):
            tau = min(taus, key=lambda q: abs(t - q * self.stride - centre))
            best_tau.append(tau)
            weight.append(float(w[t - tau * self.stride]))
        return best_tau, weight


def flat_real(d: torch.Tensor) -> torch.Tensor:
    """(..., n_frames, n_bins, 2) -> (..., n_frames * n_bins * 2) for neural networks."""
    return d.flatten(-3)


def unflat_real(z: torch.Tensor, nf: int, nb: int) -> torch.Tensor:
    return z.unflatten(-1, (nf, nb, 2))


LOG_2PI = math.log(2 * math.pi)
