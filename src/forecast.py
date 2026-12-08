"""Expanding-window, leakage-free forecasting engine.

Timing convention
-----------------
``rx`` rows are dated by the forecast *origin* t: the row t holds rx_{t+12}, which is
realised (observable) only at t + 12. At an origin T we therefore may use target
rows dated s <= T - 12 (their returns are realised by the end of month T), and
predictors dated <= T.

Within the usable window the sample is split chronologically into 85% train and
15% validation, with a 12-month embargo (rows dropped) between them so that the
overlapping 12-month returns of the last training rows do not overlap the
validation targets. Predictors are standardised with the moments of the whole
usable window (train + validation, never later data).

Models are re-estimated every ``refit_every`` months (family-specific); between
re-estimations the last fitted model is applied to the newest predictors. Every
forecast is stored in ``results/forecasts/`` and re-used on the next run.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.build import Dataset
from src.models.base import ForecastModel
from src.models.linear import PCR, PLS, CochranePiazzesi, HistMean, Penalized
from src.models.nn import NeuralNet
from src.models.trees import TreeModel

LOG = logging.getLogger("brp.forecast")


# --------------------------------------------------------------------------- #
# Model factory                                                                #
# --------------------------------------------------------------------------- #
def build_model(name: str, cfg: dict) -> ForecastModel:
    """Instantiate a model by its short name using the grids in ``cfg``."""
    m = cfg["models"]
    seed = cfg["project"]["seed"]
    if name == "hist_mean":
        return HistMean(name)
    if name == "cp":
        return CochranePiazzesi(name)
    if name.startswith("pcr"):
        return PCR(name, k=int(name[3:]))
    if name == "pls":
        return PLS(name, components=m["pls_components"], n_jobs=cfg["project"]["n_jobs"])
    if name in ("ridge", "lasso", "enet"):
        return Penalized(name, kind=name, ridge_alphas=m["ridge_alphas"], lasso_alphas=m["lasso_alphas"],
                         enet_l1_ratios=m["enet_l1_ratios"], n_jobs=cfg["project"]["n_jobs"])
    if name in ("gbrt", "rf", "ert"):
        return TreeModel(name, kind=name, grid=m[f"{name}_grid"], seed=seed, n_jobs=cfg["project"]["n_jobs"])
    if name.startswith("nn_") and name.endswith("_bbt"):
        # same architecture as the base model, trained with BBT's own settings (App. E.4, Table F.1)
        model = build_model(name[:-4], cfg)
        model.name = name
        model.params.update(m["nn_bbt_training"])
        return model
    if name.startswith("nn_"):
        nn = dict(m["nn"])
        arch = nn.pop("yields_only")
        macro = nn.pop("macro")
        nn["torch_threads"] = cfg["project"]["torch_threads"]
        nn["seed"] = seed
        if name in arch:
            return NeuralNet(name, hidden=arch[name], **nn)
        spec = dict(macro[name])
        for key in ("penalty", "dropout", "lr"):
            if key in spec:
                nn[key] = spec.pop(key)
        return NeuralNet(name, **spec, **nn)
    raise KeyError(f"unknown model {name}")


def model_family(model: ForecastModel) -> str:
    """Family used to look up ``refit_every``."""
    return model.family


# --------------------------------------------------------------------------- #
# Design matrices                                                              #
# --------------------------------------------------------------------------- #
@dataclass
class Design:
    """Aligned predictors, targets and column metadata for one experiment."""

    X: pd.DataFrame
    Y: pd.DataFrame
    fwd_cols: np.ndarray
    groups: dict[int, np.ndarray] | None


def make_design(ds: Dataset, predictors: str, maturities: list[int], macro_lag: int = 0) -> Design:
    """Build X (forwards [+ macro]) and Y (rx for ``maturities``) for a dataset."""
    X = ds.fwd.copy()
    groups = None
    if predictors == "macro":
        if ds.macro is None:
            raise ValueError(f"{ds.key} has no macro panel")
        mac = ds.macro.shift(macro_lag) if macro_lag else ds.macro
        X = X.join(mac, how="inner")
        cols = list(X.columns)
        groups = {}
        for c, g in ds.groups.items():
            groups.setdefault(int(g), []).append(cols.index(c))
        groups = {g: np.array(v) for g, v in groups.items()}
    X = X.dropna()
    Y = ds.rx[maturities].reindex(X.index)
    return Design(X, Y, np.arange(ds.fwd.shape[1]), groups)


def training_rows(dates: pd.DatetimeIndex, y_ok: np.ndarray, origin: pd.Timestamp, horizon: int,
                  window: str = "expanding", rolling_years: int = 20) -> np.ndarray:
    """Positions of rows usable for training at ``origin`` (target realised by the origin).

    Row s is usable iff s + horizon <= origin (month arithmetic) and its target exists.
    With a rolling window only the last ``rolling_years`` years of usable rows are kept.
    """
    cutoff = (origin.to_period("M") - horizon).to_timestamp("M")
    ok = (dates <= cutoff) & y_ok
    if window == "rolling":
        start = (cutoff.to_period("M") - 12 * rolling_years + 1).to_timestamp("M")
        ok &= dates >= start
    return np.where(ok)[0]


def split_train_val(rows: np.ndarray, val_fraction: float, embargo: int) -> tuple[np.ndarray, np.ndarray]:
    """Chronological train/validation split with an embargo gap of ``embargo`` rows."""
    n_val = max(1, int(round(val_fraction * len(rows))))
    val = rows[-n_val:]
    train = rows[: max(0, len(rows) - n_val - embargo)]
    return train, val


# --------------------------------------------------------------------------- #
# Engine                                                                       #
# --------------------------------------------------------------------------- #
def run_forecasts(model_name: str, design: Design, cfg: dict, first_origin: str,
                  last_origin: str | None = None, refit_every: int | None = None,
                  window: str | None = None, test_design: Design | None = None,
                  keep_models: bool = False, min_train: int = 60,
                  lookahead: bool = False) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Produce out-of-sample forecasts for every origin from ``first_origin`` on.

    Parameters
    ----------
    design:
        Training data (predictors/targets). For a cross-market transfer pass the other
        market as ``test_design``: models are trained on ``design`` and applied to the
        predictors of ``test_design`` (whose realised returns are used for evaluation). The
        benchmark forecast is then the test market's own historical mean.
    refit_every, window:
        Override the config values (robustness checks).
    keep_models:
        Return the fitted models (for permutation importance / SHAP).
    lookahead:
        DIAGNOSTIC ONLY (stage H). Train on every row dated before the origin, i.e. also
        on the 11 most recent targets that are not yet realised at the origin, with no
        embargo. This is the overlapping-target look-ahead a recursive design must avoid;
        it is run only to measure how much such a leak would raise R2_oos.

    Returns
    -------
    (forecasts, fitted) where forecasts is a long DataFrame with columns
    origin, maturity, forecast, realised, benchmark_forecast, n_train, refit_origin
    (+ forecast_s1 / forecast_s5 for seed-averaged networks).
    """
    v = cfg["validation"]
    h = cfg["samples"]["horizon"]
    test = test_design or design
    model0 = build_model(model_name, cfg)
    k = refit_every or model0.params.get("refit_every") or cfg["refit_every"][model_family(model0)]
    cv_every = model0.params.get("cv_every")  # months between hyperparameter searches (None = every refit)
    window = window or v["window"]
    dates_tr = design.X.index
    y_ok = design.Y.notna().all(axis=1).values
    origins = test.X.index[(test.X.index >= pd.Timestamp(first_origin) + pd.offsets.MonthEnd(0))
                           & test.Y.notna().all(axis=1).values]
    if last_origin:
        origins = origins[origins <= pd.Timestamp(last_origin) + pd.offsets.MonthEnd(0)]
    Xtr_all, Ytr_all = design.X.values, design.Y.values
    Yte_all, y_ok_te = test.Y.values, test.Y.notna().all(axis=1).values
    rows_out, fitted, chosen_log = [], [], []
    model, mu_x, sd_x, refit_at = None, None, None, None
    cv_idx = None
    for i, T in enumerate(origins):
        rows = training_rows(dates_tr, y_ok, T, 1 if lookahead else h, window, v["rolling_years"])
        if len(rows) < min_train:
            continue
        if model is None or (i - refit_idx) >= k:
            tr, va = split_train_val(rows, v["val_fraction"], 0 if lookahead else v["embargo"])
            mu_x = Xtr_all[rows].mean(axis=0)
            sd_x = Xtr_all[rows].std(axis=0)
            sd_x[sd_x == 0] = 1.0
            Z = (Xtr_all - mu_x) / sd_x
            fixed = None
            if cv_every and model is not None and (i - cv_idx) < cv_every:
                fixed = model.chosen
            else:
                cv_idx = i
            model = build_model(model_name, cfg)
            model.fit(Z[tr], Ytr_all[tr], Z[va], Ytr_all[va], refit_on_full=v["refit_on_full_window"],
                      fwd_cols=design.fwd_cols, groups=design.groups, fixed=fixed)
            refit_idx, refit_at = i, T
            chosen_log.append({"refit_origin": str(T.date()), "n_train": len(tr), "n_val": len(va),
                               "chosen": _jsonable(model.chosen)})
            if keep_models:
                fitted.append({"refit_origin": T, "model": model, "mu": mu_x, "sd": sd_x, "origins": []})
        x_T = ((test.X.loc[[T]].values - mu_x) / sd_x)
        fc = model.predict(x_T)[0]
        mem = model.predict_members(x_T)
        if test is design:
            bench = Ytr_all[rows].mean(axis=0)
        else:
            # Cross-market transfer: the benchmark is the TARGET market's own historical mean,
            # computed from its targets realised by the origin (same timing rule as training).
            rows_te = training_rows(test.X.index, y_ok_te, T, 1 if lookahead else h, window, v["rolling_years"])
            bench = Yte_all[rows_te].mean(axis=0)
        real = test.Y.loc[T].values
        if keep_models:
            fitted[-1]["origins"].append(T)
        for j, mat in enumerate(test.Y.columns):
            row = {"origin": T, "maturity": int(mat), "forecast": fc[j], "realised": real[j],
                   "benchmark_forecast": bench[j], "n_train": len(rows), "refit_origin": refit_at}
            if mem is not None:
                row["forecast_s1"] = mem[:1, 0, j].mean()
                row["forecast_s5"] = mem[:5, 0, j].mean()
            rows_out.append(row)
    out = pd.DataFrame(rows_out)
    out.attrs["chosen"] = chosen_log
    out.attrs["refit_every"] = k
    LOG.info("%s: %d origins, %d refits (every %d months)", model_name, out["origin"].nunique() if len(out) else 0,
             len(chosen_log), k)
    return out, fitted


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def forecast_path(cfg: dict, market: str, model: str, predictors: str, tag: str = "") -> Path:
    """File name convention: results/forecasts/{market}_{model}_{predictors}{tag}.parquet."""
    return Path(cfg["paths"]["forecasts"]) / f"{market}_{model}_{predictors}{tag}.parquet"


def cached_forecasts(cfg: dict, market: str, model: str, predictors: str, design: Design, first_origin: str,
                     tag: str = "", force: bool = False, **kw: Any) -> pd.DataFrame:
    """Run :func:`run_forecasts` unless the forecast file already exists; save it with its log."""
    path = forecast_path(cfg, market, model, predictors, tag)
    if path.exists() and not force:
        return pd.read_parquet(path)
    LOG.info("forecasting %s", path.name)
    out, _ = run_forecasts(model, design, cfg, first_origin, **kw)
    out.to_parquet(path)
    path.with_suffix(".json").write_text(json.dumps(
        {"refit_every": out.attrs.get("refit_every"), "refits": out.attrs.get("chosen", [])}, indent=1))
    return out
