"""Unrolled dynamic sum-product network (DSPN) over time-domain LOB slices.

Template construction after Melibari, Poupart, Doshi and Trimponias (PGM 2016). A
sequence of T snapshots x_1..x_T (n = F features each) is modelled by three networks:

* **Bottom network** (slice 1): K output interface nodes O_j(1) = pi_j * e_j(x_1).
* **Template network** (slice t >= 2, repeated): K input interface nodes I_i = O_i(t-1)
  and K output interface nodes

      O_j(t) = e_j(x_t) * S_j,     S_j = sum_i A[i, j] I_i

  The bijection f maps input interface node i of slice t to output node i of slice t-1.
* **Top network**: a root sum over the K output interface nodes of the last slice; for
  classification each child is multiplied by categorical label leaves,
  root = sum_j O_j(T) prod_h Cat(c_h; theta[j, h]).

The slice network of output node j is the product node
``e_j(x) = prod_b NB_{j,b}(x_{P_b})`` over a partition {P_b} of the slice variables
(learned per node), with naive-Bayes factors
``NB_{j,b}(x_P) = sum_c pi[j, b, c] prod_{f in P} N(x_f; mu[j, c, f], sd[j, c, f]^2)``.
Algorithm 1 of Melibari et al. starts from singleton blocks (a factored product of
univariate leaves); Algorithms 2-3 change the partition of one product node at a time
(see :func:`get_partition` and :func:`learn_structure`).

All queries are exact and linear in the unrolled size |C| = O(T (K^2 + K C F)):
missing features have their leaves set to 1 (log-density 0), which marginalises them.
The template is checked against the five invariance conditions by
:func:`check_template_invariance`, and unrolled copies by :func:`check_unrolled`.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_2PI = math.log(2 * math.pi)


def _bounded(raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.sigmoid(raw)


class TemplateDSPN(nn.Module):
    def __init__(self, n_features: int, n_states: int = 8, n_comp: int = 2, *,
                 n_horizons: int = 0, n_classes: int = 3, std_min: float = 0.05,
                 std_max: float = 3.0, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        k, c, f = n_states, n_comp, n_features
        self.n_features, self.n_states, self.n_comp = f, k, c
        self.n_horizons, self.n_classes = n_horizons, n_classes
        self.std_min, self.std_max = std_min, std_max
        self.init_logits = nn.Parameter(torch.zeros(k))
        self.trans_logits = nn.Parameter(2.0 * torch.eye(k) + 0.01 * torch.randn(k, k, generator=g))
        # mixture weights pi[j, b, c] of block b of node j (block ids live in [0, F))
        self.mix_logits = nn.Parameter(torch.zeros(k, f, c))
        mu = torch.randn(k, 1, f, generator=g).expand(k, c, f).clone()
        self.mu = nn.Parameter(mu)  # components start identical: a factored product of univariates
        self.raw_sd = nn.Parameter(torch.zeros(k, c, f))
        self.register_buffer("assign", torch.arange(f).repeat(k, 1))  # (K, F) block id of feature f
        if n_horizons:
            self.class_logits = nn.Parameter(0.01 * torch.randn(k, n_horizons, n_classes, generator=g))
        self.history: list[dict] = []

    # --------------------------------------------------------------- parameters
    def log_init(self):
        return F.log_softmax(self.init_logits, -1)

    def log_trans(self):
        return F.log_softmax(self.trans_logits, -1)  # A[i, j] = P(j | i): rows are from-nodes

    def sd(self):
        return _bounded(self.raw_sd, self.std_min, self.std_max)

    def log_mix(self):
        return F.log_softmax(self.mix_logits, -1)  # (K, F_blocks, C)

    def blocks(self, j: int) -> list[list[int]]:
        """Partition of the slice variables used by product node j."""
        a = self.assign[j].cpu().numpy()
        return [list(np.flatnonzero(a == b)) for b in np.unique(a)]

    # ----------------------------------------------------------- slice network
    def block_log_probs(self, x: torch.Tensor, miss: torch.Tensor) -> torch.Tensor:
        """Per (node, component, block): log prod_{f in block, observed} N(x_f): (N, K, C, F)."""
        sd = self.sd()
        z = (torch.nan_to_num(x)[:, None, None, :] - self.mu) / sd
        lp = -0.5 * (z * z + LOG_2PI) - torch.log(sd)
        lp = lp.masked_fill(miss[:, None, None, :], 0.0)
        idx = self.assign[None, :, None, :].expand_as(lp)
        return torch.zeros_like(lp).scatter_add_(-1, idx, lp)

    def emission(self, x: torch.Tensor, miss: torch.Tensor) -> torch.Tensor:
        """log e_j(x_O) for every output node j: (N, K). Empty blocks contribute log 1."""
        blk = self.block_log_probs(x, miss)
        lm = self.log_mix().transpose(1, 2)  # (K, C, F)
        return torch.logsumexp(blk + lm, dim=2).sum(-1)

    # --------------------------------------------------------------- unrolling
    def forward_messages(self, x: torch.Tensor, miss: torch.Tensor):
        """Log output-interface values of every slice, log O_j(t) (B, T, K), and emissions."""
        b, t, f = x.shape
        e = self.emission(x.reshape(b * t, f), miss.reshape(b * t, f)).view(b, t, -1)
        log_a = self.log_trans()
        alpha = self.log_init() + e[:, 0]
        alphas = [alpha]
        for s in range(1, t):
            alpha = e[:, s] + torch.logsumexp(alpha[:, :, None] + log_a, dim=1)
            alphas.append(alpha)
        return torch.stack(alphas, 1), e

    def filter(self, x: torch.Tensor, miss: torch.Tensor):
        """Exact log p(x_O) (B,) and the normalised top-node posterior log P(z_T | x_O) (B, K)."""
        alphas, _ = self.forward_messages(x, miss)
        last = alphas[:, -1]
        logp = torch.logsumexp(last, -1)
        return logp, last - logp[:, None]

    def log_prob(self, x: torch.Tensor, miss: torch.Tensor) -> torch.Tensor:
        return self.filter(x, miss)[0]

    def class_log_prob(self, post: torch.Tensor) -> torch.Tensor:
        """log P(c_h | x_O) from the top-node posterior: (B, H, n_classes)."""
        lc = F.log_softmax(self.class_logits, -1)  # (K, H, C)
        return torch.logsumexp(post[:, :, None, None] + lc[None], dim=1)

    def step(self, log_post: torch.Tensor | None, x_t: torch.Tensor, miss_t: torch.Tensor):
        """Incremental update with one tick: a single template-slice pass, O(K^2 + K C F).

        Keeps only the K output-interface values of the previous slice (normalised).
        Returns (new log posterior (B, K), log p(x_t,O | earlier observations)).
        """
        e = self.emission(x_t, miss_t)
        prior = self.log_init() if log_post is None else torch.logsumexp(
            log_post[:, :, None] + self.log_trans(), dim=1)
        joint = prior + e
        lp = torch.logsumexp(joint, -1)
        return joint - lp[:, None], lp

    def smooth(self, x: torch.Tensor, miss: torch.Tensor) -> torch.Tensor:
        """Smoothed log P(z_s = j | x_O) (B, T, K) by the backward pass."""
        alphas, e = self.forward_messages(x, miss)
        log_a = self.log_trans()
        beta = torch.zeros_like(alphas[:, -1])
        betas = [beta]
        for s in range(x.shape[1] - 1, 0, -1):
            beta = torch.logsumexp(log_a[None] + (e[:, s] + beta)[:, None, :], dim=-1)
            betas.insert(0, beta)
        logp = torch.logsumexp(alphas[:, -1], -1)
        return alphas + torch.stack(betas, 1) - logp[:, None, None]

    def posterior_mean(self, x: torch.Tensor, miss: torch.Tensor) -> torch.Tensor:
        """x with each missing entry replaced by the exact conditional mean E[x_{s,f} | x_O]."""
        b, t, f = x.shape
        gamma = self.smooth(x, miss).exp()  # (B, T, K)
        xf, mf = x.reshape(b * t, f), miss.reshape(b * t, f)
        blk = self.block_log_probs(xf, mf)  # (N, K, C, Fb)
        lm = self.log_mix().transpose(1, 2)
        r = torch.softmax(blk + lm, dim=2)  # P(component | node, block's observed vars)
        r = torch.gather(r, -1, self.assign[None, :, None, :].expand_as(r))  # (N, K, C, F)
        node_mean = (r * self.mu).sum(2)  # (N, K, F)
        mean = torch.einsum("nk,nkf->nf", gamma.reshape(b * t, -1), node_mean).view(b, t, f)
        return torch.where(miss, mean, torch.nan_to_num(x))

    # ----------------------------------------------------------------- learning
    @torch.no_grad()
    def init_from_data(self, snapshots: np.ndarray, seed: int = 0) -> None:
        """Node means at random training snapshots (shared by a node's components)."""
        rng = np.random.default_rng(seed)
        pts = torch.as_tensor(snapshots[rng.integers(0, len(snapshots), self.n_states)],
                              dtype=self.mu.dtype, device=self.mu.device)
        self.mu.copy_(pts[:, None, :].expand_as(self.mu))

    def objective(self, x, miss, labels, gen_weight: float, class_weight):
        """Per-window gen_weight * log p(x_O) / T + weighted sum_h log P(c_h | x_O)."""
        logp, post = self.filter(x, miss)
        obj = gen_weight * logp / x.shape[1]
        cond = None
        if self.n_horizons and labels is not None:
            lc = self.class_log_prob(post)  # (B, H, C)
            ll = torch.gather(lc, -1, labels[..., None]).squeeze(-1)  # (B, H)
            w = class_weight[torch.arange(self.n_horizons, device=x.device)[None], labels]
            cond = (w * ll).sum(-1)
            obj = obj + cond
        return obj, logp

    def fit(self, train, val, *, gen_weight: float = 1.0, class_weight=None, epochs: int = 10,
            batch_size: int = 256, lr: float = 1e-2, patience: int = 3, max_batches=None,
            select: str = "objective", log=print, name: str = "dspn") -> "TemplateDSPN":
        """Adam on the hybrid objective with early stopping on the validation score.

        ``train``/``val`` yield (window, labels). ``select`` is ``objective`` (the hybrid
        objective) or ``loglik`` (generative validation log-likelihood, used by the
        structure search).
        """
        dev = self.mu.device
        if class_weight is None:
            class_weight = torch.ones(max(self.n_horizons, 1), self.n_classes, device=dev)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        best, best_state, bad = -float("inf"), None, 0
        for ep in range(1, epochs + 1):
            t0 = time.time()
            self.train()
            tot, nb = 0.0, 0
            for x, lab in train.batches(batch_size, shuffle=True):
                miss = torch.isnan(x)
                obj, _ = self.objective(x, miss, lab, gen_weight, class_weight)
                loss = -obj.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 10.0)
                opt.step()
                tot, nb = tot + loss.item(), nb + 1
                if max_batches and nb >= max_batches:
                    break
            score, ll = self.evaluate(val, gen_weight, class_weight)
            crit = ll if select == "loglik" else score
            self.history.append({"epoch": ep, "train_loss": tot / nb, "val_objective": score,
                                 "val_loglik_per_tick": ll, "seconds": time.time() - t0})
            log(f"[{name}] epoch {ep:02d} train {tot / nb:.4f} val obj {score:.4f} "
                f"val log p(x)/tick {ll:.4f} ({time.time() - t0:.1f}s)")
            if crit > best + 1e-4:
                best, best_state, bad = crit, copy.deepcopy(self.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            self.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def evaluate(self, val, gen_weight: float, class_weight) -> tuple[float, float]:
        self.eval()
        objs, lls, n = 0.0, 0.0, 0
        for x, lab in val.batches(2048, shuffle=False):
            obj, logp = self.objective(x, torch.isnan(x), lab, gen_weight, class_weight)
            objs += float(obj.sum())
            lls += float((logp / x.shape[1]).sum())
            n += len(x)
        return objs / n, lls / n

    def circuit_size(self, t: int) -> int:
        """Edges of the circuit unrolled over t slices (|C|)."""
        k, c, f = self.n_states, self.n_comp, self.n_features
        n_blocks = sum(len(self.blocks(j)) for j in range(k))
        # leaf -> NB product, NB product -> NB sum, NB sum -> node product, S_j -> node product
        slice_edges = k * c * f + n_blocks * c + n_blocks + k
        template = k * k + k + slice_edges  # input interface -> S_j, node product -> O_j
        top = k * (1 + self.n_horizons * self.n_classes)
        return int(t * template + top)


# ------------------------------------------------------------------ invariance
@dataclass(eq=False)
class Node:
    kind: str  # "leaf" | "sum" | "product" | "interface"
    scope: frozenset
    children: list = field(default_factory=list)
    name: str = ""


PAST = ("past",)


def template_graph(model: TemplateDSPN):
    """Symbolic template network of ``model``.

    Variables of slice t are tokens ("x", f); the input interface nodes all span every
    variable of the earlier slices, represented by the token ``PAST``. Returns
    (input interface nodes, output interface nodes, all nodes, slice variables).
    """
    k, c, f = model.n_states, model.n_comp, model.n_features
    slice_vars = frozenset(("x", v) for v in range(f))
    inputs = [Node("interface", frozenset([PAST]), name=f"I{i}") for i in range(k)]
    nodes = list(inputs)
    outputs = []
    for j in range(k):
        s = Node("sum", frozenset([PAST]), list(inputs), name=f"S{j}")
        factors = []
        for b, block in enumerate(model.blocks(j)):
            comps = []
            for cc in range(c):
                leaves = [Node("leaf", frozenset([("x", v)]), name=f"N{j},{cc},{v}") for v in block]
                nodes += leaves
                comps.append(Node("product", frozenset().union(*(lf.scope for lf in leaves)), leaves,
                                  name=f"NBp{j},{b},{cc}"))
            nodes += comps
            factors.append(Node("sum", comps[0].scope, comps, name=f"NB{j},{b}"))
        nodes += factors
        prod = Node("product", frozenset().union(s.scope, *(fa.scope for fa in factors)), [s, *factors],
                    name=f"P{j}")
        out = Node("sum", prod.scope, [prod], name=f"O{j}")
        nodes += [s, prod, out]
        outputs.append(out)
    return inputs, outputs, nodes, slice_vars


def _local_ok(node: Node) -> bool:
    """Completeness of sums and decomposability of products, recomputing scopes from children."""
    if node.kind == "sum":
        return all(ch.scope == node.scope for ch in node.children)
    if node.kind == "product":
        seen = set()
        for ch in node.children:
            if seen & ch.scope:
                return False
            seen |= ch.scope
        return frozenset(seen) == node.scope
    return True


def check_template_invariance(inputs, outputs, nodes, slice_vars) -> dict[str, bool]:
    """The five invariance conditions of Melibari et al. (2016), with f(i) = outputs[i]."""
    k = len(inputs)
    pairs = [(i, j) for i in range(k) for j in range(k)]
    sc_in = [n.scope for n in inputs]
    sc_out = [n.scope for n in outputs]
    return {
        "1_inputs_exclude_slice_vars": all(not (s & slice_vars) for s in sc_in),
        "2_inputs_equal_or_disjoint": all(sc_in[i] == sc_in[j] or not (sc_in[i] & sc_in[j])
                                         for i, j in pairs),
        "3_equal_iff_f_equal": all((sc_in[i] == sc_in[j]) == (sc_out[i] == sc_out[j]) for i, j in pairs),
        "4_disjoint_iff_f_disjoint": all((not (sc_in[i] & sc_in[j])) == (not (sc_out[i] & sc_out[j]))
                                         for i, j in pairs),
        "5_complete_and_decomposable": all(_local_ok(n) for n in nodes),
    }


def check_unrolled(model: TemplateDSPN, t: int) -> bool:
    """Unroll bottom + (t-1) templates + top with concrete scopes and check validity."""
    k = model.n_states
    prev = None
    all_nodes = []
    for s in range(t):
        inputs, outputs, nodes, _ = template_graph(model)
        sub = {PAST: frozenset(("x", q, v) for q in range(s) for v in range(model.n_features))}

        def concrete(scope):
            out = set()
            for tok in scope:
                out |= sub[PAST] if tok == PAST else {("x", s, tok[1])}
            return frozenset(out)

        for n in nodes:
            n.scope = concrete(n.scope)
        if s == 0:  # bottom network: no input interface nodes
            for j in range(k):
                prod = outputs[j].children[0]
                prod.children = [ch for ch in prod.children if ch.name != f"S{j}"]
            nodes = [n for n in nodes if n.kind != "interface" and not n.name.startswith("S")]
        else:
            for i, node in enumerate(inputs):  # f: input interface i <- output node i of slice s-1
                node.kind, node.children = "sum", [prev[i]]
        all_nodes += nodes
        prev = outputs
    root = Node("sum", prev[0].scope, list(prev), name="root")
    all_nodes.append(root)
    full = frozenset(("x", q, v) for q in range(t) for v in range(model.n_features))
    return root.scope == full and all(_local_ok(n) for n in all_nodes)


# ------------------------------------------------------------ structure search
def get_partition(blocks: list[list[int]], corr: np.ndarray, rng: np.random.Generator,
                  p_merge: float = 0.6) -> list[list[int]]:
    """Propose a new partition of a product node's scope (our reading of GetPartition).

    Either merge a random block with a partner drawn in proportion to their mean absolute
    correlation, or split a multi-variable block in two along the sign of the Fiedler
    vector of its |correlation| graph. Every proposal is a partition of the same scope,
    so the template stays complete, decomposable and invariant.
    """
    blocks = [list(b) for b in blocks]
    multi = [i for i, b in enumerate(blocks) if len(b) > 1]
    if len(blocks) > 1 and (not multi or rng.random() < p_merge):
        a = int(rng.integers(len(blocks)))
        others = [i for i in range(len(blocks)) if i != a]
        score = np.array([np.abs(corr[np.ix_(blocks[a], blocks[o])]).mean() for o in others]) + 1e-3
        o = others[int(rng.choice(len(others), p=score / score.sum()))]
        merged = sorted(blocks[a] + blocks[o])
        return [b for i, b in enumerate(blocks) if i not in (a, o)] + [merged]
    if not multi:
        return blocks
    i = multi[int(rng.integers(len(multi)))]
    vars_ = blocks[i]
    w = np.abs(corr[np.ix_(vars_, vars_)])
    lap = np.diag(w.sum(1)) - w
    vec = np.linalg.eigh(lap)[1][:, 1]
    left = [v for v, s in zip(vars_, vec) if s < 0]
    right = [v for v, s in zip(vars_, vec) if s >= 0]
    if not left or not right:
        half = len(vars_) // 2
        left, right = vars_[:half], vars_[half:]
    return [b for q, b in enumerate(blocks) if q != i] + [left, right]


@torch.no_grad()
def apply_partition(model: TemplateDSPN, j: int, new_blocks: list[list[int]],
                    rng: np.random.Generator, noise: float = 0.3) -> None:
    """Replace node j's product by naive-Bayes factors over ``new_blocks``.

    Blocks that changed get fresh mixture weights and perturbed components (breaking the
    symmetry of identical components); unchanged blocks keep their parameters.
    """
    old = {tuple(b) for b in model.blocks(j)}
    old_assign = model.assign[j].clone()
    old_mix = model.mix_logits[j].clone()
    new_blocks = sorted((sorted(int(v) for v in b) for b in new_blocks), key=lambda b: b[0])
    assign = torch.empty(model.n_features, dtype=torch.long, device=model.assign.device)
    new_mix = torch.zeros_like(old_mix)
    sd = model.sd()[j]
    for q, block in enumerate(new_blocks):
        assign[block] = q
        if tuple(block) in old:  # unchanged block: carry its mixture weights to the new id
            new_mix[q] = old_mix[old_assign[block[0]]]
            continue
        eps = torch.as_tensor(rng.standard_normal((model.n_comp, len(block))), dtype=model.mu.dtype,
                              device=model.mu.device)
        model.mu[j, :, block] = model.mu[j, :, block] + noise * sd[:, block] * eps
    model.assign[j] = assign
    model.mix_logits[j] = new_mix


def learn_structure(make_model, train, val, corr: np.ndarray, *, k_grid=(1, 2, 4, 8, 16),
                    search_iters: int = 8, fit_kw: dict | None = None, search_fit_kw: dict | None = None,
                    seed: int = 0, log=print):
    """Algorithm 1 (factored initialisation, increasing K) then Algorithms 2-3 (local search).

    ``make_model(k)`` returns an initialised model with K = k interface nodes. Candidates
    are scored by the validation log-likelihood per tick. Returns (model, trace).
    """
    fit_kw = dict(fit_kw or {})
    search_fit_kw = dict(search_fit_kw or fit_kw)
    rng = np.random.default_rng(seed)
    trace = {"k_search": [], "local_search": []}
    best, best_ll = None, -float("inf")
    for k in k_grid:
        m = make_model(k).fit(train, val, select="loglik", log=log, name=f"dspn-k{k}", **fit_kw)
        ll = max(h["val_loglik_per_tick"] for h in m.history)
        trace["k_search"].append({"k": k, "val_loglik_per_tick": ll})
        log(f"[structure] Algorithm 1: K={k} val log p(x)/tick {ll:.4f}")
        if ll > best_ll + 1e-3:
            best, best_ll = m, ll
        else:
            break
    for it in range(search_iters):
        j = int(rng.integers(best.n_states))
        proposal = get_partition(best.blocks(j), corr, rng)
        cand = copy.deepcopy(best)
        cand.history = []
        apply_partition(cand, j, proposal, rng)
        cand.fit(train, val, select="loglik", log=log, name=f"dspn-search{it}", **search_fit_kw)
        ll = max(h["val_loglik_per_tick"] for h in cand.history)
        # control: the incumbent structure fine-tuned for the same number of steps, so that a
        # move is accepted for its structure and not for the extra training it received
        ctrl = copy.deepcopy(best)
        ctrl.history = []
        ctrl.fit(train, val, select="loglik", log=log, name=f"dspn-control{it}", **search_fit_kw)
        ctrl_ll = max(h["val_loglik_per_tick"] for h in ctrl.history)
        accepted = ll > ctrl_ll + 1e-4
        sizes = sorted((len(b) for b in proposal), reverse=True)[:4]
        trace["local_search"].append({"iter": it, "node": j, "n_blocks": len(proposal),
                                      "largest_blocks": sizes, "val_loglik_per_tick": ll,
                                      "control_val_loglik_per_tick": ctrl_ll,
                                      "accepted": bool(accepted)})
        log(f"[structure] local search {it}: node {j} -> {len(proposal)} blocks {sizes}, "
            f"val {ll:.4f} vs control {ctrl_ll:.4f} {'ACCEPT' if accepted else 'reject'}")
        best, best_ll = (cand, ll) if accepted else (ctrl, ctrl_ll)
    return best, trace
