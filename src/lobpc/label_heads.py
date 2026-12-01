"""Label-aware top networks for the template DSPN.

The medium milestone's DSPN classifies the FI-2010 direction labels from the posterior of the
last slice's K interface nodes alone: root = sum_j O_j(T) prod_h Cat(c_h; theta[j, h]). That
posterior forgets the recent trajectory quickly, which is one reason its Macro-F1 stayed at
about 0.38. Two richer top networks are built here. Both are smooth and decomposable, keep the
template (so the five invariance conditions still hold), and keep every query exact and linear
in the circuit size under missing ticks: a missing variable's leaf is still set to 1.

* :class:`PathHeadDSPN`, label leaves over the last L slices. The last L - 1 template copies
  of the unrolled circuit are expanded in the top network: their interior sum nodes are split
  into one product per child, so the top network has a product node for every path
  (z_{T-L+1}, ..., z_T) of interface nodes,

      root = sum_path O_{z_{T-L+1}}(T-L+1) prod_{s} A[z_{s-1}, z_s] e_{z_s}(x_s)
                       * prod_h Cat(c_h; theta[path, h]).

  Each product multiplies an interface node (scope: everything up to slice T-L+1), slice
  networks of disjoint later slices and label leaves, so it is decomposable; all products
  share the full scope, so the root is smooth. The label posterior is a function of the exact
  joint posterior of the last L interface nodes. Cost: O(K^L) per window at the top and per
  streaming tick; L = 1 is the medium head.
* :class:`RegimeDSPN`, a regime top network. The root mixes R regime circuits that share
  every leaf (the slice networks) but have their own initial and template sum-node weights:

      root = sum_r w_r sum_j O^r_j(T) prod_h Cat(c_h; theta[r, j, h]).

  It is one DSPN with R K interface nodes whose template sum weights are block diagonal (a
  regime cannot change inside a window) and whose slice networks are tied across blocks. The
  regime posterior integrates the evidence of the whole window, so the label depends on the
  dynamics of the entire trajectory, not just its last slice. Cost: O(R K^2 + K C F) per tick.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models.dspn import Node, PAST, TemplateDSPN, _local_ok


# --------------------------------------------------------------------- base head
def with_label_head(base: TemplateDSPN, n_horizons: int, n_classes: int = 3, seed: int = 0) -> TemplateDSPN:
    """A copy of a (generative) DSPN with the medium milestone's last-slice label head."""
    m = TemplateDSPN(base.n_features, base.n_states, base.n_comp, n_horizons=n_horizons, n_classes=n_classes,
                     std_min=base.std_min, std_max=base.std_max, seed=seed).to(base.mu.device)
    state = {k: v for k, v in base.state_dict().items() if k != "class_logits"}
    m.load_state_dict(state, strict=False)
    return m


def tick_fn(model: TemplateDSPN):
    """Streaming classifier ``(state, x_t, miss_t) -> (state, log P(c_h | x_{1:t}))`` for any head."""
    if hasattr(model, "tick"):
        return model.tick

    def tick(state, x_t, miss_t):
        post, _ = model.step(state, x_t, miss_t)
        return post, model.class_log_prob(post)

    return tick


# ------------------------------------------------------------------- path head
class PathHeadDSPN(TemplateDSPN):
    """Label leaves over the joint posterior of the last ``n_slices`` interface nodes."""

    def __init__(self, n_features: int, n_states: int = 8, n_comp: int = 2, *, n_slices: int = 2,
                 n_horizons: int = 3, n_classes: int = 3, std_min: float = 0.05, std_max: float = 3.0,
                 seed: int = 0):
        super().__init__(n_features, n_states, n_comp, n_horizons=n_horizons, n_classes=n_classes,
                         std_min=std_min, std_max=std_max, seed=seed)
        self.n_slices = n_slices
        g = torch.Generator().manual_seed(seed + 1)
        self.class_logits = nn.Parameter(0.01 * torch.randn(n_states ** n_slices, n_horizons, n_classes,
                                                            generator=g))

    @classmethod
    def from_base(cls, base: TemplateDSPN, n_slices: int, n_horizons: int, n_classes: int = 3,
                  seed: int = 0) -> "PathHeadDSPN":
        m = cls(base.n_features, base.n_states, base.n_comp, n_slices=n_slices, n_horizons=n_horizons,
                n_classes=n_classes, std_min=base.std_min, std_max=base.std_max, seed=seed).to(base.mu.device)
        state = {k: v for k, v in base.state_dict().items() if k != "class_logits"}
        m.load_state_dict(state, strict=False)
        return m

    def path_joint(self, alphas: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """log p(x_{1:T}, z_{T-L+1..T}) for every path, flattened in row-major order: (B, K^L)."""
        t = alphas.shape[1]
        if t < self.n_slices:
            raise ValueError(f"windows of {t} slices are shorter than the label path ({self.n_slices})")
        log_a = self.log_trans()
        j = alphas[:, t - self.n_slices]
        for s in range(t - self.n_slices + 1, t):
            last = log_a[torch.arange(j.shape[1], device=j.device) % self.n_states]  # (K^m, K)
            j = (j[:, :, None] + last[None] + e[:, s][:, None, :]).flatten(1)
        return j

    def filter(self, x: torch.Tensor, miss: torch.Tensor):
        """Exact log p(x_O) and the normalised posterior over label paths (B, K^L)."""
        alphas, e = self.forward_messages(x, miss)
        joint = self.path_joint(alphas, e)
        logp = torch.logsumexp(joint, -1)
        return logp, joint - logp[:, None]

    def class_log_prob(self, post: torch.Tensor) -> torch.Tensor:
        """log P(c_h | x_O) = log sum_path P(path | x_O) theta[path, h, c], as one matrix product
        (the path posterior is normalised, so no K^L x H x C intermediate is needed)."""
        p = torch.softmax(self.class_logits, -1).flatten(1)  # (K^L, H C)
        q = torch.exp(post) @ p
        return torch.log(q.clamp_min(1e-30)).view(len(post), self.n_horizons, self.n_classes)

    def tick(self, state, x_t: torch.Tensor, miss_t: torch.Tensor):
        """Streaming update of the posterior over the last L interface nodes, O(K^L) per tick.

        At the first tick the earlier path positions are copies of z_1; from tick L on, the
        state is the exact posterior of z_{t-L+1..t} given x_{1:t}.
        """
        k, L = self.n_states, self.n_slices
        e = self.emission(x_t, miss_t)
        if state is None:
            post = self.log_init() + e
            post = post - torch.logsumexp(post, -1, keepdim=True)
            idx = torch.arange(k, device=e.device)
            flat = sum(idx * k ** p for p in range(L))  # the path (j, j, ..., j)
            state = post.new_full((len(post), k ** L), float("-inf"))
            state[:, flat] = post
        else:
            m = torch.logsumexp(state.view(len(state), k, -1), 1)  # drop the oldest node
            last = self.log_trans()[torch.arange(m.shape[1], device=m.device) % k]
            state = (m[:, :, None] + last[None] + e[:, None, :]).flatten(1)
            state = state - torch.logsumexp(state, -1, keepdim=True)
        return state, self.class_log_prob(state)

    def circuit_size(self, t: int) -> int:
        k, L = self.n_states, self.n_slices
        top = sum(k ** p for p in range(2, L + 1)) + k ** L * (1 + self.n_horizons * self.n_classes)
        return int(super().circuit_size(t) - k * (1 + self.n_horizons * self.n_classes) + top)


def path_top_network_valid(model: PathHeadDSPN) -> bool:
    """Symbolic check that the expanded top network over the last L slices is smooth and
    decomposable (scopes: PAST for the interface node, one token per later slice, labels)."""
    k, L, h = model.n_states, model.n_slices, max(model.n_horizons, 1)
    labels = frozenset(("c", q) for q in range(h))
    slice_scope = [frozenset(("x", s, v) for v in range(model.n_features)) for s in range(L)]
    iface = [Node("interface", frozenset([PAST]), name=f"O{j}") for j in range(k)]
    nodes, prods = list(iface), []
    for path in range(k ** L):
        digits = [(path // k ** (L - 1 - p)) % k for p in range(L)]
        children = [iface[digits[0]]]
        for s in range(1, L):
            children.append(Node("leaf", slice_scope[s], name=f"e{digits[s]}@{s}"))
        children.append(Node("leaf", labels, name=f"theta{path}"))
        scope = frozenset().union(*(c.scope for c in children))
        prods.append(Node("product", scope, children, name=f"P{path}"))
    root = Node("sum", prods[0].scope, prods, name="root")
    nodes += prods + [root]
    return all(_local_ok(n) for n in nodes)


# --------------------------------------------------------------- regime network
class RegimeDSPN(TemplateDSPN):
    """R regime circuits with tied slice networks and their own sum weights, mixed at the root."""

    def __init__(self, n_features: int, n_states: int = 8, n_comp: int = 2, *, n_regimes: int = 4,
                 n_horizons: int = 3, n_classes: int = 3, std_min: float = 0.05, std_max: float = 3.0,
                 seed: int = 0):
        super().__init__(n_features, n_states, n_comp, n_horizons=n_horizons, n_classes=n_classes,
                         std_min=std_min, std_max=std_max, seed=seed)
        k, r = n_states, n_regimes
        g = torch.Generator().manual_seed(seed + 2)
        self.n_base, self.n_regimes = k, r
        self.n_states = k * r  # interface nodes of the (block-structured) template
        self.regime_logits = nn.Parameter(torch.zeros(r))
        self.init_logits = nn.Parameter(torch.zeros(r, k))
        self.trans_logits = nn.Parameter((2.0 * torch.eye(k) + 0.01 * torch.randn(r, k, k, generator=g)))
        self.class_logits = nn.Parameter(0.01 * torch.randn(r * k, n_horizons, n_classes, generator=g))

    @classmethod
    def from_base(cls, base: TemplateDSPN, n_regimes: int, n_horizons: int, n_classes: int = 3,
                  noise: float = 0.5, seed: int = 0) -> "RegimeDSPN":
        """Regimes start from the base DSPN's sum weights, perturbed to break their symmetry."""
        m = cls(base.n_features, base.n_states, base.n_comp, n_regimes=n_regimes, n_horizons=n_horizons,
                n_classes=n_classes, std_min=base.std_min, std_max=base.std_max, seed=seed).to(base.mu.device)
        g = torch.Generator().manual_seed(seed + 3)
        with torch.no_grad():
            for name in ("mu", "raw_sd", "mix_logits", "assign"):
                getattr(m, name).copy_(getattr(base, name))
            m.init_logits.copy_(base.init_logits[None].expand_as(m.init_logits))
            eps = noise * torch.randn(m.trans_logits.shape, generator=g).to(m.trans_logits)
            m.trans_logits.copy_(base.trans_logits[None] + eps)
        return m

    # sum weights of the R K-node template
    def log_init(self):
        lr = F.log_softmax(self.regime_logits, -1)[:, None]
        return (lr + F.log_softmax(self.init_logits, -1)).reshape(-1)

    def log_trans(self):
        k, r = self.n_base, self.n_regimes
        blocks = F.log_softmax(self.trans_logits, -1)  # (R, K, K)
        out = blocks.new_full((r * k, r * k), float("-inf"))
        for q in range(r):
            out[q * k:(q + 1) * k, q * k:(q + 1) * k] = blocks[q]
        return out

    # tied slice networks
    def blocks(self, j: int) -> list[list[int]]:
        return super().blocks(j % self.n_base)

    def emission(self, x: torch.Tensor, miss: torch.Tensor) -> torch.Tensor:
        return super().emission(x, miss).repeat(1, self.n_regimes)  # node r K + j uses slice network j

    def posterior_mean(self, x: torch.Tensor, miss: torch.Tensor) -> torch.Tensor:
        b, t, f = x.shape
        gamma = self.smooth(x, miss).exp().view(b, t, self.n_regimes, self.n_base).sum(2)
        xf, mf = x.reshape(b * t, f), miss.reshape(b * t, f)
        blk = self.block_log_probs(xf, mf)
        lm = self.log_mix().transpose(1, 2)
        r = torch.softmax(blk + lm, dim=2)
        r = torch.gather(r, -1, self.assign[None, :, None, :].expand_as(r))
        node_mean = (r * self.mu).sum(2)
        mean = torch.einsum("nk,nkf->nf", gamma.reshape(b * t, -1), node_mean).view(b, t, f)
        return torch.where(miss, mean, torch.nan_to_num(x))

    def regime_posterior(self, post: torch.Tensor) -> torch.Tensor:
        return torch.logsumexp(post.view(len(post), self.n_regimes, self.n_base), -1)

    def circuit_size(self, t: int) -> int:
        k, r, c, f = self.n_base, self.n_regimes, self.n_comp, self.n_features
        n_blocks = sum(len(super(RegimeDSPN, self).blocks(j)) for j in range(k))
        slice_edges = k * c * f + n_blocks * c + n_blocks + k  # shared by all regimes
        template = r * (k * k + 2 * k) + slice_edges
        top = r * k * (1 + self.n_horizons * self.n_classes) + r
        return int(t * template + top)


def make_head(kind: str, base: TemplateDSPN, n_horizons: int, seed: int = 0, **kw) -> TemplateDSPN:
    """``last`` (medium head), ``path`` (``n_slices``) or ``regime`` (``n_regimes``)."""
    if kind == "last":
        return with_label_head(base, n_horizons, seed=seed)
    if kind == "path":
        return PathHeadDSPN.from_base(base, kw["n_slices"], n_horizons, seed=seed)
    if kind == "regime":
        return RegimeDSPN.from_base(base, kw["n_regimes"], n_horizons, noise=kw.get("noise", 0.5), seed=seed)
    raise ValueError(f"unknown head '{kind}'")


__all__ = ["PathHeadDSPN", "RegimeDSPN", "make_head", "path_top_network_valid", "tick_fn", "with_label_head"]
