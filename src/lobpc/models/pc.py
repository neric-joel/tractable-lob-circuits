"""Static, smooth and decomposable probabilistic circuit with Gaussian leaves (cirkit).

The circuit models the joint density p(x, y) of a flattened LOB window x and the
forecast targets y. Smoothness and decomposability make every query below exact and
linear in the circuit size:

* Marginal likelihood log p(x_O): the leaves of missing variables are replaced by their
  integral (1, i.e. 0 in log-space) and the circuit is evaluated once.
* Expected prediction E[y_h | x_O]: with all targets marginalised, the gradient of
  log p(x_O) with respect to each leaf's log-output is that leaf's posterior
  responsibility. Every induced tree contains exactly one leaf per variable, so
  p(y_h | x_O) = sum_l r_l N(y_h; mu_l, sigma_l^2) over the leaves l of y_h, giving the
  conditional mean and variance in closed form (one forward and one backward pass).
* Conditional likelihood log p(y | x_O) = log p(x_O, y) - log p(x_O), and per-target
  interval probabilities P(|Y_k - y_k| <= delta | x_O) from the mixture CDF.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from cirkit.backend.torch.layers import TorchInputLayer
from cirkit.pipeline import PipelineContext
from cirkit.pipeline import compile as compile_circuit
from cirkit.symbolic.initializers import NormalInitializer
from cirkit.symbolic.parameters import Parameter, ScaledSigmoidParameter, TensorParameter
from cirkit.templates import data_modalities, utils

from ..metrics import mixture_interval_logprob, mixture_quantile


def _stddev_factory(vmin: float, vmax: float):
    def factory(shape):
        return Parameter.from_unary(
            ScaledSigmoidParameter(shape, vmin=vmin, vmax=vmax),
            TensorParameter(*shape, initializer=NormalInitializer()),
        )
    return factory


class StaticPC:
    """Gaussian-leaf PC over ``num_x`` evidence variables followed by ``num_y`` targets."""

    def __init__(self, num_x: int, num_y: int, *, region_graph: str = "random-binary-tree",
                 num_units: int = 32, num_input_units: int | None = None,
                 sum_product_layer: str = "cp", std_min: float = 0.05, std_max: float = 2.0,
                 y_std_min: float | None = None, rg_data: np.ndarray | None = None,
                 device: str = "cpu", seed: int = 0):
        torch.manual_seed(seed)
        self.num_x, self.num_y = num_x, num_y
        self.num_vars = num_x + num_y
        self.device = torch.device(device)
        rg_kwargs = {"num_features": self.num_vars}
        if region_graph == "chow-liu-tree":
            if rg_data is None:
                raise ValueError("chow-liu-tree needs rg_data")
            rg_kwargs = {"data": torch.as_tensor(rg_data, dtype=torch.float32)}
        # Target leaves may use a smaller std floor so that the point mass of zero returns
        # can be represented sharply.
        x_leaf = {"name": "gaussian", "args": {"stddev_factory": _stddev_factory(std_min, std_max)}}
        y_leaf = {"name": "gaussian",
                  "args": {"stddev_factory": _stddev_factory(y_std_min or std_min, std_max)}}
        symbolic = data_modalities.tabular_data(
            region_graph=region_graph,
            input_layers=[x_leaf] * num_x + [y_leaf] * num_y,
            num_input_units=num_input_units or num_units,
            sum_product_layer=sum_product_layer,
            num_sum_units=num_units,
            sum_weight_param=utils.Parameterization(activation="softmax",
                                                    initialization="normal"),
            **rg_kwargs,
        )
        assert symbolic.is_smooth and symbolic.is_decomposable
        ctx = PipelineContext(backend="torch", semiring="lse-sum", fold=True, optimize=True)
        with ctx:
            self.circuit = compile_circuit(symbolic)
        self.circuit.to(self.device)
        self.y_vars = torch.arange(num_x, self.num_vars, device=self.device)
        self.history: list[dict] = []

    # ------------------------------------------------------------------ queries
    @property
    def input_layers(self) -> list[TorchInputLayer]:
        return [m for m in self.circuit.layers if isinstance(m, TorchInputLayer)]

    def _evaluate(self, x: torch.Tensor, miss: torch.Tensor, track: bool = False):
        """log p(x_O) for a batch, with per-sample marginalisation of ``miss`` (True = missing)."""
        tracked = []

        def layer_fn(layer, xin):
            out = layer(xin)  # (F, B, K) log-densities
            if not isinstance(layer, TorchInputLayer):
                return out
            m = miss[:, layer.scope_idx[:, 0]].T.unsqueeze(-1)  # (F, B, 1)
            out = torch.where(m, layer.integrate().expand_as(out), out)
            if track:
                delta = torch.zeros_like(out, requires_grad=True)
                tracked.append((layer, delta))
                out = out + delta
            return out

        x = torch.nan_to_num(x, nan=0.0)
        logp = self.circuit.evaluate(x, module_fn=layer_fn)[0, :, 0]
        return logp, tracked

    def _full(self, x: np.ndarray, miss_x: np.ndarray, y: np.ndarray | None):
        b = len(x)
        y_arr = np.zeros((b, self.num_y), np.float32) if y is None else y
        miss_y = np.full((b, self.num_y), y is None)
        xf = torch.as_tensor(np.concatenate([x, y_arr], 1), dtype=torch.float32, device=self.device)
        mf = torch.as_tensor(np.concatenate([miss_x, miss_y], 1), device=self.device)
        return xf, mf

    @torch.no_grad()
    def log_prob(self, x: np.ndarray, miss_x: np.ndarray, y: np.ndarray | None = None,
                 batch_size: int = 8192) -> np.ndarray:
        """log p(x_O) (targets marginalised) or log p(x_O, y) when ``y`` is given."""
        out = []
        for s in range(0, len(x), batch_size):
            xf, mf = self._full(x[s:s + batch_size], miss_x[s:s + batch_size],
                                None if y is None else y[s:s + batch_size])
            out.append(self._evaluate(xf, mf)[0].cpu())
        return torch.cat(out).numpy()

    def _mixtures(self, x: np.ndarray, miss_x: np.ndarray, batch_size: int):
        """Yield (start, log p(x_O), mixtures) per batch.

        ``mixtures[k] = (w, mu, sd)``, each of shape (B, M): the exact marginal predictive
        p(y_k | x_O) = sum_m w[:, m] N(mu[:, m], sd[:, m]^2) over the leaves of y_k,
        weighted by their responsibilities.
        """
        for s in range(0, len(x), batch_size):
            xf, mf = self._full(x[s:s + batch_size], miss_x[s:s + batch_size], None)
            with torch.enable_grad():
                logp, tracked = self._evaluate(xf, mf, track=True)
                grads = torch.autograd.grad(logp.sum(), [d for _, d in tracked])
            comps: list[list] = [[] for _ in range(self.num_y)]
            with torch.no_grad():
                for (layer, _), g in zip(tracked, grads):
                    var_of_fold = layer.scope_idx[:, 0]  # (F,)
                    folds = torch.nonzero(var_of_fold >= self.num_x).flatten().tolist()
                    if not folds:
                        continue
                    mu_all, sd_all = layer.mean(), layer.stddev()  # (F, K)
                    for f in folds:
                        k = int(var_of_fold[f]) - self.num_x
                        comps[k].append((g[f], mu_all[f], sd_all[f]))  # g[f]: (B, K)
                mixtures = []
                for k in range(self.num_y):
                    w = torch.cat([c[0] for c in comps[k]], dim=1)
                    mixtures.append((w, torch.cat([c[1] for c in comps[k]]).expand_as(w),
                                     torch.cat([c[2] for c in comps[k]]).expand_as(w)))
            yield s, logp.detach(), mixtures

    def predict(self, x: np.ndarray, miss_x: np.ndarray, batch_size: int = 8192):
        """Exact conditional predictive distribution of each target given the evidence.

        Returns (mean, var, log p(x_O), median); mean, var and median have shape
        (B, num_y).
        """
        means, variances, logps, medians = [], [], [], []
        for _, logp, mixtures in self._mixtures(x, miss_x, batch_size):
            with torch.no_grad():
                m1 = torch.stack([(w * mu).sum(1) for w, mu, _ in mixtures], 1)
                m2 = torch.stack([(w * (sd ** 2 + mu ** 2)).sum(1) for w, mu, sd in mixtures], 1)
                med = torch.stack([mixture_quantile(w, mu, sd, 0.5) for w, mu, sd in mixtures], 1)
            means.append(m1.cpu())
            variances.append((m2 - m1 ** 2).clamp_min(1e-8).cpu())
            medians.append(med.cpu())
            logps.append(logp.cpu())
        return (torch.cat(means).numpy(), torch.cat(variances).numpy(),
                torch.cat(logps).numpy(), torch.cat(medians).numpy())

    def interval_log_prob(self, x: np.ndarray, miss_x: np.ndarray, y: np.ndarray,
                          delta: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        """Exact per-target log P(|Y_k - y_k| <= delta_k | x_O), shape (B, num_y)."""
        out = []
        for s, _, mixtures in self._mixtures(x, miss_x, batch_size):
            yt = torch.as_tensor(y[s:s + batch_size], dtype=torch.float32, device=self.device)
            with torch.no_grad():
                out.append(torch.stack([mixture_interval_logprob(w, mu, sd, yt[:, k], float(delta[k]))
                                        for k, (w, mu, sd) in enumerate(mixtures)], 1).cpu())
        return torch.cat(out).numpy()

    def cond_log_prob(self, x: np.ndarray, miss_x: np.ndarray, y: np.ndarray,
                      batch_size: int = 8192) -> np.ndarray:
        """Exact log p(y | x_O) = log p(x_O, y) - log p(x_O)."""
        return (self.log_prob(x, miss_x, y, batch_size)
                - self.log_prob(x, miss_x, None, batch_size))

    # ----------------------------------------------------------------- learning
    @torch.no_grad()
    def init_means_from_data(self, data: np.ndarray, seed: int = 0) -> None:
        """Initialise every Gaussian leaf mean at a random training value of its variable."""
        rng = np.random.default_rng(seed)
        data_t = torch.as_tensor(data, dtype=torch.float32)
        for layer in self.input_layers:
            mean_param = next(layer.mean.parameters())  # raw (F, K) tensor, identity map
            f, k = mean_param.shape
            rows = torch.as_tensor(rng.integers(0, len(data), size=(f, k)))
            cols = layer.scope_idx[:, 0].cpu().unsqueeze(1).expand(f, k)
            mean_param.copy_(data_t[rows, cols].to(mean_param.device))

    def _batch_loss(self, xy: torch.Tensor, cond_weight: float) -> torch.Tensor:
        no_miss = torch.zeros_like(xy, dtype=torch.bool)
        joint, _ = self._evaluate(xy, no_miss)
        loss = -joint.mean()
        if cond_weight > 0:
            miss_y = no_miss.clone()
            miss_y[:, self.num_x:] = True
            marg_x, _ = self._evaluate(xy, miss_y)
            loss = loss - cond_weight * (joint - marg_x).mean()
        return loss

    def fit(self, train_xy: np.ndarray, val_xy: np.ndarray, *, epochs: int = 20,
            batch_size: int = 1024, lr: float = 1e-2, cond_weight: float = 1.0,
            patience: int = 3, log=print) -> "StaticPC":
        """Maximum likelihood (optionally hybrid with the conditional term) with Adam."""
        self.init_means_from_data(train_xy)
        opt = torch.optim.Adam(self.circuit.parameters(), lr=lr)
        train_t = torch.as_tensor(train_xy, dtype=torch.float32)
        val_t = torch.as_tensor(val_xy, dtype=torch.float32)
        best, best_state, bad = float("inf"), None, 0
        for ep in range(1, epochs + 1):
            t0 = time.time()
            self.circuit.train()
            perm = torch.randperm(len(train_t))
            tot, nb = 0.0, 0
            for s in range(0, len(perm), batch_size):
                xy = train_t[perm[s:s + batch_size]].to(self.device)
                loss = self._batch_loss(xy, cond_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot, nb = tot + loss.item(), nb + 1
            self.circuit.eval()
            with torch.no_grad():
                vl = np.mean([self._batch_loss(val_t[s:s + 8192].to(self.device), cond_weight).item()
                              for s in range(0, len(val_t), 8192)])
            self.history.append({"epoch": ep, "train_loss": tot / nb, "val_loss": float(vl),
                                 "seconds": time.time() - t0})
            log(f"[pc] epoch {ep:02d} train {tot / nb:.4f} val {vl:.4f} ({time.time() - t0:.1f}s)")
            if vl < best - 1e-4:
                best, best_state, bad = vl, copy.deepcopy(self.circuit.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            self.circuit.load_state_dict(best_state)
        return self
