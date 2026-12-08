"""Neural networks: yields-only MLPs and the macro group-ensemble network.

Architecture
------------
A network is a set of *branches* whose outputs are concatenated and mapped to all
maturities by one linear output layer (multi-output, as in the paper):

* yields-only MLP:   one branch = forward rates -> hidden layers (e.g. [3], [5, 3]).
* macro dense net:   forward-rate branch + one dense branch over all macro series.
* group ensemble:    forward-rate branch + one small sub-network per macro group
  (block-diagonal layers), i.e. the paper's "group-ensemble" architecture where
  each economic category gets its own hidden representation.

Training (per re-estimation)
----------------------------
ReLU, Adam, MSE on standardised targets, mini-batches, L1 + L2 weight penalty
and dropout, early stopping on the validation set. All hyperparameter
combinations x seeds are trained *simultaneously* as one batched ensemble (each
member has its own weights, mini-batch order and early-stopping state), which
makes seed averaging cheap. The configuration with the lowest validation MSE of
its seed-averaged forecast is selected, and the forecast is the average over its
``seeds`` members (seed averaging, as in the paper).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from src.models.base import ForecastModel, TargetScaler


@dataclass
class Branch:
    """One input branch: predictor columns, hidden sizes, optional block (group) structure."""

    cols: np.ndarray                 # column indices into X
    hidden: list[int]                # hidden units per layer (per block if blocks given)
    blocks: list[np.ndarray] | None = None  # positions (within cols) of each group


class EnsembleLinear(nn.Module):
    """E independent linear layers applied in one batched matmul, with an optional fixed mask."""

    def __init__(self, E: int, d_in: int, d_out: int, mask: torch.Tensor | None, gen: torch.Generator):
        super().__init__()
        bound = 1.0 / np.sqrt(d_in if mask is None else max(1.0, float(mask.sum(0).float().mean())))
        self.W = nn.Parameter((torch.rand(E, d_in, d_out, generator=gen) * 2 - 1) * bound)
        self.b = nn.Parameter((torch.rand(E, 1, d_out, generator=gen) * 2 - 1) * bound)
        self.register_buffer("mask", mask.float() if mask is not None else torch.ones(d_in, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.b, x, self.W * self.mask)

    def weight(self) -> torch.Tensor:
        return self.W * self.mask


class EnsembleNet(nn.Module):
    """Batched multi-branch network: E members, shared architecture, independent weights."""

    def __init__(self, E: int, branches: list[Branch], n_out: int, dropout: torch.Tensor, seed: int,
                 batch_norm: bool = False):
        super().__init__()
        self.batch_norm = batch_norm
        self.bn = nn.ParameterList()
        gen = torch.Generator().manual_seed(seed)
        self.branches = branches
        self.layers = nn.ModuleList()
        self.register_buffer("p", dropout.view(E, 1, 1))
        width = 0
        for br in branches:
            mods, d_in = [], len(br.cols)
            blocks = br.blocks or [np.arange(len(br.cols))]
            sizes_in = [len(b) for b in blocks]
            for h in br.hidden:
                d_out = h * len(blocks)
                mask = torch.zeros(d_in, d_out)
                r0 = 0
                for g, s_in in enumerate(sizes_in):
                    mask[r0:r0 + s_in, g * h:(g + 1) * h] = 1
                    r0 += s_in
                mods.append(EnsembleLinear(E, d_in, d_out, mask if len(blocks) > 1 else None, gen))
                d_in, sizes_in = d_out, [h] * len(blocks)
            self.layers.append(nn.ModuleList(mods))
            if batch_norm:  # per-member scale/shift and running moments, shape (E, 1, d)
                k = len(self.layers) - 1
                self.bn.append(nn.Parameter(torch.ones(E, 1, d_in)))
                self.bn.append(nn.Parameter(torch.zeros(E, 1, d_in)))
                self.register_buffer(f"bn_rm{k}", torch.zeros(E, 1, d_in))
                self.register_buffer(f"bn_rv{k}", torch.ones(E, 1, d_in))
            width += d_in
        self.out = EnsembleLinear(E, width, n_out, None, gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (E, B, p) -> (E, B, n_out)."""
        hs = []
        for k, (br, mods) in enumerate(zip(self.branches, self.layers)):
            h = x[:, :, br.cols]
            for li, lin in enumerate(mods):
                h = torch.relu(lin(h))
                if self.batch_norm and li == len(mods) - 1:
                    h = self._bn(k, h)
                if self.training:
                    keep = (torch.rand_like(h) >= self.p).float()
                    h = h * keep / (1 - self.p)
            hs.append(h)
        return self.out(torch.cat(hs, dim=2))

    def _bn(self, k: int, h: torch.Tensor) -> torch.Tensor:
        """Batch normalisation of the last hidden layer of branch k (BBT App. E.4), per member."""
        rm, rv = getattr(self, f"bn_rm{k}"), getattr(self, f"bn_rv{k}")
        if self.training:
            mu, var = h.mean(dim=1, keepdim=True), h.var(dim=1, unbiased=False, keepdim=True)
            with torch.no_grad():
                rm.mul_(0.9).add_(0.1 * mu)
                rv.mul_(0.9).add_(0.1 * var)
        else:
            mu, var = rm, rv
        return self.bn[2 * k] * (h - mu) / torch.sqrt(var + 1e-5) + self.bn[2 * k + 1]

    def penalty(self, lam: torch.Tensor) -> torch.Tensor:
        """Per-member elastic (L1 + L2) penalty on all weights (not biases): shape (E,)."""
        tot = torch.zeros_like(lam)
        for lin in [m for mods in self.layers for m in mods] + [self.out]:
            w = lin.weight()
            tot = tot + w.abs().sum(dim=(1, 2)) + (w ** 2).sum(dim=(1, 2))
        return lam * tot


def train_ensemble(branches: list[Branch], Xtr: np.ndarray, Ztr: np.ndarray, Xva: np.ndarray, Zva: np.ndarray,
                   lam: np.ndarray, drop: np.ndarray, lr: float, batch: int, max_epochs: int, patience: int,
                   seed: int, optimizer: str = "adam", batch_norm: bool = False) -> EnsembleNet:
    """Train E members jointly with independent mini-batches and per-member early stopping.

    Returns the network with every member's weights restored to its best validation epoch.
    """
    E = len(lam)
    torch.manual_seed(seed)
    net = EnsembleNet(E, branches, Ztr.shape[1], torch.tensor(drop, dtype=torch.float32), seed, batch_norm)
    if optimizer == "sgd_nesterov":  # BBT App. E.4: SGD with Nesterov momentum
        opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, nesterov=True)
    else:
        opt = torch.optim.Adam(net.parameters(), lr=lr)
    xtr, ztr = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ztr, dtype=torch.float32)
    xva = torch.tensor(Xva, dtype=torch.float32).expand(E, -1, -1)
    zva = torch.tensor(Zva, dtype=torch.float32)
    lam_t = torch.tensor(lam, dtype=torch.float32)
    n = len(xtr)
    best = torch.full((E,), float("inf"))
    since = torch.zeros(E)
    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    gen = torch.Generator().manual_seed(seed + 1)
    for _ in range(max_epochs):
        net.train()
        perm = torch.argsort(torch.rand(E, n, generator=gen), dim=1)
        for i in range(0, n, batch):
            idx = perm[:, i:i + batch]
            pred = net(xtr[idx])
            loss_m = ((pred - ztr[idx]) ** 2).mean(dim=(1, 2)) + net.penalty(lam_t)
            opt.zero_grad()
            loss_m.sum().backward()  # members are independent: summing keeps their gradients separate
            opt.step()
        net.eval()
        with torch.no_grad():
            v = ((net(xva) - zva) ** 2).mean(dim=(1, 2))
        improved = v < best - 1e-7
        best = torch.where(improved, v, best)
        since = torch.where(improved, torch.zeros_like(since), since + 1)
        if improved.any():
            for k, val in net.state_dict().items():
                if k.endswith(".W") or k.endswith(".b") or k.startswith("bn"):
                    best_state[k][improved] = val[improved].detach().clone()
        if bool((since > patience).all()):
            break
    net.load_state_dict(best_state)
    net.eval()
    return net


class NeuralNet(ForecastModel):
    """Seed-averaged, validation-tuned network (yields-only or macro, dense or group ensemble)."""

    family = "nn"

    def __init__(self, name: str, **params: Any):
        super().__init__(name, **params)
        self.needs_groups = params.get("group_hidden") is not None or params.get("macro_hidden") is not None

    def _branches(self, n_cols: int, fwd_cols: np.ndarray, groups: dict[int, np.ndarray] | None) -> list[Branch]:
        p = self.params
        if p.get("hidden") is not None:  # yields-only MLP on all inputs
            return [Branch(np.arange(n_cols), list(p["hidden"]))]
        brs = [Branch(fwd_cols, list(p["fwd_hidden"]))]
        mac = np.setdiff1d(np.arange(n_cols), fwd_cols)
        if p.get("macro_hidden") is not None:
            brs.append(Branch(mac, list(p["macro_hidden"])))
        else:
            order = np.concatenate([groups[g] for g in sorted(groups)])
            pos, blocks = 0, []
            for g in sorted(groups):
                blocks.append(np.arange(pos, pos + len(groups[g])))
                pos += len(groups[g])
            brs.append(Branch(order, list(p["group_hidden"]), blocks))
        return brs

    def fit(self, Xtr, Ytr, Xva, Yva, refit_on_full=True, fwd_cols=None, groups=None, fixed=None, **kw):
        """Train every (lr, penalty, dropout) x seed member; keep the best configuration.

        ``fwd_cols`` are the forward-rate column positions in X and ``groups`` maps a
        group id to the macro column positions (both supplied by the engine).
        NNs keep the early-stopped weights: there is no refit on train + validation.
        """
        p = self.params
        torch.set_num_threads(p.get("torch_threads", 4))
        self.ys = TargetScaler().fit(Ytr)
        ztr, zva = self.ys.transform(Ytr), self.ys.transform(Yva)
        fwd_cols = np.arange(Xtr.shape[1]) if fwd_cols is None else np.asarray(fwd_cols)
        self.branch_spec = self._branches(Xtr.shape[1], fwd_cols, groups)
        S = int(p["seeds"])
        if fixed:  # re-estimate weights only, with hyperparameters chosen at the last tuning date
            combos, lrs = [(fixed["penalty"], fixed["dropout"])], [fixed["lr"]]
        else:
            combos, lrs = list(itertools.product(p["penalty"], p["dropout"])), list(p["lr"])
        results = []
        for li, lr in enumerate(lrs):
            lam = np.repeat([c[0] for c in combos], S)
            drop = np.repeat([c[1] for c in combos], S)
            net = train_ensemble(self.branch_spec, Xtr, ztr, Xva, zva, lam, drop, lr, p["batch_size"],
                                 p["max_epochs"], p["patience"], seed=p.get("seed", 0) + 1000 * li,
                                 optimizer=p.get("optimizer", "adam"), batch_norm=p.get("batch_norm", False))
            with torch.no_grad():
                pv = net(torch.tensor(Xva, dtype=torch.float32).expand(len(lam), -1, -1)).numpy()
            for ci, (pen, dr) in enumerate(combos):
                members = slice(ci * S, (ci + 1) * S)
                avg = pv[members].mean(axis=0)
                results.append((float(np.mean((avg - zva) ** 2)), lr, pen, dr, net, members))
        loss, lr, pen, dr, net, members = min(results, key=lambda r: r[0])
        self.chosen = {"lr": lr, "penalty": pen, "dropout": dr, "val_mse": loss}
        self.net, self.members = net, members
        return self

    def predict_members(self, X):
        E = self.net.out.W.shape[0]
        with torch.no_grad():
            z = self.net(torch.tensor(X, dtype=torch.float32).expand(E, -1, -1)).numpy()[self.members]
        return np.stack([self.ys.inverse(m) for m in z])

    def predict(self, X):
        return self.predict_members(X).mean(axis=0)
