"""Run every forecasting experiment (estimation only; evaluation lives in report.py).

Experiments
-----------
A  US replication (paper sample 1971:08-2018:12): all models, yields-only and yields+macro.
B  US extended to the latest month: the main models; evaluated in full and 2019-latest.
C  Germany, yields-only (Bundesbank curve from the 1970s): all yields-only models.
D  Cross-market transfer: train on US, forecast Germany, and vice versa.
E  Germany with macro: EA-MD-QD Germany panel (short sample) and US FRED-MD as a
   global macro proxy (long sample).
F  Robustness: refit frequency, macro lag, GSW yields, rolling window (seed
   sensitivity, sub-periods, gamma and transaction costs come from A/B in report.py).
G  Interpretability: permutation importance by macro group (group-ensemble NN and
   random forest) and SHAP (random forest).
H  Diagnostic: the same models trained with an overlapping-target look-ahead
   (targets not yet realised at the origin), to measure how much such a leak would
   raise R2_oos. Never used for any reported result other than that table.
I  BBT training settings: the main networks (NN 1 layer on yields, group ensemble on
   macro) trained with SGD + Nesterov momentum, batch normalisation, up to 1000 epochs,
   monthly re-estimation and hyperparameters re-tuned every 5 years.

Usage::

    python -m src.pipeline                 # everything (uses cached forecasts)
    python -m src.pipeline --stages A C    # a subset
    python -m src.pipeline --force         # ignore cached forecasts
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.data.build import load_dataset
from src.forecast import cached_forecasts, forecast_path, make_design, run_forecasts
from src.interpret import permutation_importance_by_group, shap_by_group
from src.utils import load_config, set_global_seed, setup_logging, timed

LOG = logging.getLogger("brp.pipeline")
YIELD_ONLY = {"hist_mean", "cp", "pcr3", "pcr5", "pcr10"}


def _first_origin_with(design, min_train: int, horizon: int = 12) -> str:
    """First origin with at least ``min_train`` realised training targets."""
    idx = design.X.index
    return str((idx[min(len(idx) - 1, min_train + horizon)]).date())


def stage_a(cfg: dict, force: bool) -> None:
    """US replication: every model, both predictor sets."""
    ds = load_dataset("us_rep", cfg["paths"]["processed"])
    s = cfg["samples"]
    first = s["us_replication"]["oos_first_origin"]
    mats = s["maturities"]
    dy, dm = make_design(ds, "yields", mats), make_design(ds, "macro", mats)
    for m in cfg["experiments"]["yields_models"]:
        cached_forecasts(cfg, "us", m, "yields", dy, first, force=force)
    for m in cfg["experiments"]["macro_models"]:
        if m in ("nn_group_ens", "rf"):
            continue  # run in stage G with the fitted models kept for interpretability
        cached_forecasts(cfg, "us", m, "macro", dm, first, force=force)
    stage_g(cfg, force)


def stage_b(cfg: dict, force: bool) -> None:
    """US sample extended to the latest available month."""
    ds = load_dataset("us_ext", cfg["paths"]["processed"])
    e = cfg["samples"]["us_extended"]
    mats = cfg["samples"]["maturities"]
    dy, dm = make_design(ds, "yields", mats), make_design(ds, "macro", mats)
    for m in cfg["experiments"]["extension_models"]:
        if m.startswith("nn_group"):
            cached_forecasts(cfg, "usext", m, "macro", dm, e["oos_first_origin"], force=force)
        else:
            cached_forecasts(cfg, "usext", m, "yields", dy, e["oos_first_origin"], force=force)
    for m in ("enet", "rf"):
        cached_forecasts(cfg, "usext", m, "macro", dm, e["oos_first_origin"], force=force)


def stage_c(cfg: dict, force: bool) -> None:
    """Germany, yields only, long Bundesbank sample."""
    ds = load_dataset("de_yields", cfg["paths"]["processed"])
    dy = make_design(ds, "yields", cfg["samples"]["maturities"])
    for m in cfg["experiments"]["yields_models"]:
        cached_forecasts(cfg, "de", m, "yields", dy, cfg["samples"]["de_yields"]["oos_first_origin"], force=force)


def stage_d(cfg: dict, force: bool) -> None:
    """Cross-market transfer of forward-rate models (US <-> Germany)."""
    mats = cfg["samples"]["maturities"]
    us = make_design(load_dataset("us_ext", cfg["paths"]["processed"]), "yields", mats)
    de = make_design(load_dataset("de_yields", cfg["paths"]["processed"]), "yields", mats)
    first = cfg["samples"]["de_yields"]["oos_first_origin"]
    for m in ("hist_mean", "cp", "pcr3", "enet", "nn_1l"):
        cached_forecasts(cfg, "us2de", m, "yields", us, first, test_design=de, force=force)
        cached_forecasts(cfg, "de2us", m, "yields", de, first, test_design=us, force=force)


def stage_e(cfg: dict, force: bool) -> None:
    """Germany with macro: EA-MD-QD (short) and US FRED-MD proxy (long)."""
    proc = Path(cfg["paths"]["processed"])
    mats = cfg["samples"]["maturities"]
    if (proc / "de_macro.parquet").exists():
        ds = load_dataset("de", proc)
        dy, dm = make_design(ds, "yields", mats), make_design(ds, "macro", mats)
        first = _first_origin_with(dy, cfg["samples"]["de_macro"]["min_train_obs"])
        LOG.info("German macro sample: first OOS origin %s", first)
        for m in cfg["experiments"]["de_macro_models"]:
            pred = "yields" if m in YIELD_ONLY or m == "nn_1l" else "macro"
            cached_forecasts(cfg, "demac", m, pred, dy if pred == "yields" else dm, first, force=force)
    else:
        LOG.error("no German macro panel: stage E (EA-MD-QD) skipped")
    ds = load_dataset("de_usmacro", proc)
    dm = make_design(ds, "macro", mats)
    for m in ("enet", "rf", "nn_group_ens"):
        cached_forecasts(cfg, "deusmac", m, "macro", dm, cfg["samples"]["de_yields"]["oos_first_origin"], force=force)


def stage_f(cfg: dict, force: bool) -> None:
    """Robustness runs that need new estimation."""
    proc = cfg["paths"]["processed"]
    mats = cfg["samples"]["maturities"]
    first = cfg["samples"]["us_replication"]["oos_first_origin"]
    ds = load_dataset("us_rep", proc)
    dy, dm = make_design(ds, "yields", mats), make_design(ds, "macro", mats)
    # refit frequency: a fast model refitted monthly vs annually
    cached_forecasts(cfg, "us", "ridge", "yields", dy, first, tag="_refit12", refit_every=12, force=force)
    cached_forecasts(cfg, "us", "ridge", "yields", dy, first, tag="_refit1", refit_every=1, force=force)
    # macro published with a one-month delay
    dm_lag = make_design(ds, "macro", mats, macro_lag=1)
    for m in ("enet", "nn_group_ens"):
        cached_forecasts(cfg, "us", m, "macro", dm_lag, first, tag="_lag1", force=force)
    # rolling 20-year window
    for m in ("cp", "pcr3", "enet", "nn_1l"):
        cached_forecasts(cfg, "us", m, "yields", dy, first, tag="_roll20", window="rolling", force=force)
    # GSW instead of Liu-Wu yields
    if (Path(proc) / "us_gsw_fwd.parquet").exists():
        g = load_dataset("us_gsw", proc)
        gy, gm = make_design(g, "yields", mats), make_design(g, "macro", mats)
        for m in ("hist_mean", "cp", "pcr3", "enet", "nn_1l"):
            cached_forecasts(cfg, "usgsw", m, "yields", gy, first, force=force)
        cached_forecasts(cfg, "usgsw", "nn_group_ens", "macro", gm, first, force=force)


def stage_g(cfg: dict, force: bool) -> None:
    """Group-ensemble NN and RF on US macro, keeping fitted models for importance/SHAP."""
    ds = load_dataset("us_rep", cfg["paths"]["processed"])
    dm = make_design(ds, "macro", cfg["samples"]["maturities"])
    first = cfg["samples"]["us_replication"]["oos_first_origin"]
    rob = Path(cfg["paths"]["robustness"])
    for m in ("nn_group_ens", "rf"):
        fpath = forecast_path(cfg, "us", m, "macro")
        ipath = Path(cfg["paths"]["tables"]) / f"importance_{m}_us.csv"
        if fpath.exists() and ipath.exists() and not force:
            continue
        fc, fitted = run_forecasts(m, dm, cfg, first, keep_models=True)
        fc.to_parquet(fpath)
        imp = permutation_importance_by_group(fitted, dm, fc, seed=cfg["project"]["seed"])
        imp.to_csv(ipath, index=False)
        if m == "rf":
            shap_by_group(fitted, dm).to_csv(Path(cfg["paths"]["tables"]) / "shap_rf_us.csv", index=False)
    rob.mkdir(exist_ok=True)


def stage_h(cfg: dict, force: bool) -> None:
    """Look-ahead diagnostic on the US replication sample (see module docstring)."""
    ds = load_dataset("us_rep", cfg["paths"]["processed"])
    mats = cfg["samples"]["maturities"]
    first = cfg["samples"]["us_replication"]["oos_first_origin"]
    dy, dm = make_design(ds, "yields", mats), make_design(ds, "macro", mats)
    for m in ("pcr3", "enet", "rf", "nn_1l"):
        cached_forecasts(cfg, "us", m, "yields", dy, first, tag="_lookahead", lookahead=True, force=force)
    for m in ("rf", "nn_group_ens"):
        cached_forecasts(cfg, "us", m, "macro", dm, first, tag="_lookahead", lookahead=True, force=force)


def stage_i(cfg: dict, force: bool) -> None:
    """Main networks re-estimated with BBT's own training settings (see module docstring)."""
    ds = load_dataset("us_rep", cfg["paths"]["processed"])
    mats = cfg["samples"]["maturities"]
    first = cfg["samples"]["us_replication"]["oos_first_origin"]
    cached_forecasts(cfg, "us", "nn_group_ens_bbt", "macro", make_design(ds, "macro", mats), first, force=force)
    cached_forecasts(cfg, "us", "nn_1l_bbt", "yields", make_design(ds, "yields", mats), first, force=force)


STAGES = {"A": stage_a, "B": stage_b, "C": stage_c, "D": stage_d, "E": stage_e, "F": stage_f, "G": stage_g, "H": stage_h, "I": stage_i}


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="*", default=list("ABCDEFHI"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fast", action="store_true", help="fast_mode (overrides config)")
    args = ap.parse_args(argv)
    cfg = load_config(fast_mode=True if args.fast else None)
    set_global_seed(cfg["project"]["seed"])
    for st in args.stages:
        with timed(f"forecast stage {st}"):
            STAGES[st](cfg, args.force)


if __name__ == "__main__":
    main()
