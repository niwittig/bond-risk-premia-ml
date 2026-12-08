"""Interpretability: which macro groups drive the forecasts?

* Out-of-sample permutation importance by group: for every re-estimation, the
  fitted model forecasts its own out-of-sample origins with the columns of one
  group jointly permuted across the whole OOS period (same permutation for all
  re-estimations). Importance = R2_oos(original) - R2_oos(permuted), averaged
  over ``n_repeats`` permutations and over maturities. Forward rates are treated
  as one more "group".
* SHAP (TreeExplainer) for the tree model at the last re-estimation, mean |SHAP|
  aggregated by group.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data.groups import GROUP_NAMES
from src.evaluate import r2_oos
from src.forecast import Design

LOG = logging.getLogger("brp.interpret")


def _oos_predictions(fitted: list[dict], X: pd.DataFrame) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Stack each fitted model's predictions for the origins it covered."""
    idx, preds = [], []
    for f in fitted:
        Z = (X.loc[f["origins"]].values - f["mu"]) / f["sd"]
        preds.append(f["model"].predict(Z))
        idx.extend(f["origins"])
    return pd.DatetimeIndex(idx), np.vstack(preds)


def permutation_importance_by_group(fitted: list[dict], design: Design, fc: pd.DataFrame,
                                    n_repeats: int = 5, seed: int = 0) -> pd.DataFrame:
    """Drop in pooled R2_oos when a group's columns are permuted (higher = more important)."""
    rng = np.random.default_rng(seed)
    groups = {"Forward rates": design.fwd_cols}
    for g, cols in (design.groups or {}).items():
        groups[GROUP_NAMES.get(g, str(g))] = cols
    oos_idx = pd.DatetimeIndex(sorted({o for f in fitted for o in f["origins"]}))
    bench = fc.pivot(index="origin", columns="maturity", values="benchmark_forecast").loc[oos_idx]
    bench = bench[[c for c in bench.columns if c != 0]]
    real = design.Y.loc[oos_idx].values
    idx, base = _oos_predictions(fitted, design.X)
    base_r2 = np.mean([r2_oos(real[:, j], base[:, j], bench.values[:, j]) for j in range(real.shape[1])])
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = design.X.copy()
            perm = rng.permutation(len(oos_idx))
            Xp.iloc[Xp.index.get_indexer(oos_idx), cols] = design.X.loc[oos_idx].values[perm][:, cols]
            _, pp = _oos_predictions(fitted, Xp)
            r2p = np.mean([r2_oos(real[:, j], pp[:, j], bench.values[:, j]) for j in range(real.shape[1])])
            drops.append(base_r2 - r2p)
        rows.append({"group": name, "importance_r2_drop": float(np.mean(drops)), "n_series": len(cols)})
    out = pd.DataFrame(rows).sort_values("importance_r2_drop", ascending=False)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def shap_by_group(fitted: list[dict], design: Design) -> pd.DataFrame:
    """Mean |SHAP| by group for the last fitted tree model (RF/ERT multi-output or GBRT)."""
    import shap

    last = fitted[-1]
    model = last["model"]
    X = (design.X.loc[: last["refit_origin"]].values - last["mu"]) / last["sd"]
    X = X[-min(len(X), 240):]
    vals = []
    for est in model.models:
        sv = shap.TreeExplainer(est).shap_values(X)
        sv = np.asarray(sv)
        if sv.ndim == 3:  # multi-output -> average |SHAP| over outputs
            sv = np.abs(sv).mean(axis=-1 if sv.shape[-1] != X.shape[1] else 0)
        vals.append(np.abs(sv).mean(axis=0))
    imp = np.mean(vals, axis=0)
    groups = {"Forward rates": design.fwd_cols}
    for g, cols in (design.groups or {}).items():
        groups[GROUP_NAMES.get(g, str(g))] = cols
    rows = [{"group": n, "mean_abs_shap": float(imp[c].sum()), "n_series": len(c)} for n, c in groups.items()]
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False)
