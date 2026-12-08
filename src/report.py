"""Evaluate cached forecasts and write every table, figure and RESULTS_SUMMARY.md.

Reads only ``results/forecasts/*.parquet`` and ``data/processed/``; it never
re-estimates a model, so estimation and evaluation stay separate.

Tables -> results/tables (CSV numeric + Markdown formatted)
Robustness -> results/robustness
Figures -> results/figures (PNG, 300 dpi)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.data.build import load_dataset  # noqa: E402
from src.economic import cer_table, strategy_returns, strategy_table  # noqa: E402
from src.evaluate import add_portfolio, cssed, dm_matrix, evaluate_forecasts, stars  # noqa: E402
from src.forecast import forecast_path  # noqa: E402
from src.utils import ROOT, load_config, setup_logging, timed  # noqa: E402

LOG = logging.getLogger("brp.report")

NAMES = {
    "hist_mean": "Historical mean (EH)", "cp": "Cochrane-Piazzesi", "pcr3": "PCR (3 PCs)",
    "pcr5": "PCR (5 PCs)", "pcr10": "PCR (10 PCs)", "pls": "PLS", "ridge": "Ridge", "lasso": "Lasso",
    "enet": "Elastic net", "gbrt": "Boosted trees", "rf": "Random forest", "ert": "Extra trees",
    "nn_1l": "NN 1 layer (3)", "nn_2l": "NN 2 layers (3-3)", "nn_3l": "NN 3 layers (3-3-3)",
    "nn_macro_dense": "NN dense macro (32)", "nn_group_ens": "NN group ensemble",
    "nn_group_ens_small": "NN group ensemble (small)",
    "nn_group_ens_bbt": "NN group ensemble", "nn_1l_bbt": "NN 1 layer (3)",
}
FAMILY = {"cp": "lin", "pcr3": "lin", "pcr5": "lin", "pcr10": "lin", "pls": "lin", "ridge": "lin",
          "lasso": "lin", "enet": "lin", "gbrt": "tree", "rf": "tree", "ert": "tree"}

# Euro-area recessions, CEPR-EABCN Euro Area Business Cycle Dating Committee (peak to trough, quarters).
CEPR_RECESSIONS = [("1974-07", "1975-03"), ("1980-01", "1982-09"), ("1992-01", "1993-09"),
                   ("2008-01", "2009-06"), ("2011-07", "2013-03"), ("2019-10", "2020-06")]

# Plot style: reference categorical palette (light mode), recessive axes, thin marks.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
})


# --------------------------------------------------------------------------- #
# I/O helpers                                                                  #
# --------------------------------------------------------------------------- #
class Reporter:
    """Collects tables and figures and remembers captions for RESULTS_SUMMARY.md."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.tables = Path(cfg["paths"]["tables"])
        self.rob = Path(cfg["paths"]["robustness"])
        self.figs = Path(cfg["paths"]["figures"])
        self.captions: list[tuple[str, str]] = []
        self.facts: dict[str, object] = {}
        self.mats = cfg["samples"]["maturities"]
        self.ew = cfg["samples"].get("ew_maturities", self.mats)
        self.rep = cfg["samples"]["report_maturities"]
        self.lags = cfg["inference"]["nw_lags"]

    def fc(self, market: str, model: str, pred: str, tag: str = "") -> pd.DataFrame | None:
        """Load a forecast file with the EW portfolio appended (None if missing)."""
        p = forecast_path(self.cfg, market, model, pred, tag)
        if not p.exists():
            return None
        df = pd.read_parquet(p)
        df["origin"] = pd.to_datetime(df["origin"])
        return add_portfolio(df, self.ew)

    def save_table(self, df: pd.DataFrame, name: str, caption: str, robustness: bool = False,
                   md: pd.DataFrame | None = None) -> None:
        """Write CSV (numeric) and Markdown (formatted) versions of a table."""
        folder = self.rob if robustness else self.tables
        df.to_csv(folder / f"{name}.csv", index=True)
        (folder / f"{name}.md").write_text(f"**{caption}**\n\n" + (md if md is not None else df).to_markdown() + "\n")
        self.captions.append((f"{folder.name}/{name}.csv / .md", caption))

    def save_fig(self, fig, name: str, caption: str) -> None:
        fig.tight_layout()
        fig.savefig(self.figs / f"{name}.png", dpi=300, facecolor="white")
        plt.close(fig)
        self.captions.append((f"figures/{name}.png", caption))


def r2_grid(rep: Reporter, market: str, models: list[str], pred: str, col: str = "forecast", tag: str = "",
            start: str | None = None, end: str | None = None, mask=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """R2_oos (%) table and its formatted version with Clark-West stars, models x maturities."""
    num, fmt = {}, {}
    for m in models:
        f = rep.fc(market, m, pred, tag)
        if f is None or (col not in f):
            continue
        ev = evaluate_forecasts(f, rep.lags, col, start, end, mask)
        if ev.empty:
            continue
        ev = ev.set_index("maturity")
        cols = [c for c in [*rep.rep, 0] if c in ev.index]
        num[NAMES.get(m, m)] = (100 * ev.loc[cols, "r2_oos"]).rename(lambda c: "EW" if c == 0 else f"{c}y")
        fmt[NAMES.get(m, m)] = pd.Series(
            [f"{100 * ev.loc[c, 'r2_oos']:.1f}{stars(ev.loc[c, 'cw_p'])}" for c in cols],
            index=["EW" if c == 0 else f"{c}y" for c in cols])
        num[NAMES.get(m, m)]["n_oos"] = ev["n_oos"].iloc[0]
        num[NAMES.get(m, m)]["n_train_first"] = ev["n_train_first"].iloc[0]
    return pd.DataFrame(num).T, pd.DataFrame(fmt).T


def best_of(table: pd.DataFrame, keys: list[str]) -> str | None:
    """Model key with the highest EW R2_oos among ``keys`` present in ``table``."""
    cand = {k: float(np.max(table.loc[[NAMES[k]], "EW"])) for k in keys if NAMES.get(k) in table.index}
    return max(cand, key=cand.get) if cand else None


def recession_mask(index: pd.DatetimeIndex, market: str) -> pd.Series:
    """Boolean recession indicator by month: NBER (FRED USREC) for the US, CEPR for Germany."""
    if market.startswith("us"):
        path = ROOT / "data" / "raw" / "USREC.csv"
        if not path.exists():
            LOG.warning("USREC.csv missing: no recession split")
            return pd.Series(False, index=index)
        usrec = pd.read_csv(path)
        usrec.index = pd.to_datetime(usrec.iloc[:, 0]).dt.to_period("M").dt.to_timestamp("M")
        return usrec.iloc[:, 1].astype(bool).reindex(index).fillna(False)
    s = pd.Series(False, index=index)
    for a, b in CEPR_RECESSIONS:
        s[(s.index >= pd.Timestamp(a)) & (s.index <= pd.Timestamp(b) + pd.offsets.MonthEnd(0))] = True
    return s


# --------------------------------------------------------------------------- #
# Report sections                                                              #
# --------------------------------------------------------------------------- #
def us_replication(rep: Reporter) -> dict:
    """Tables R1-R3, DM matrix, CER and strategy tables, figures for the US replication."""
    cfg = rep.cfg
    ym = [m for m in cfg["experiments"]["yields_models"] if m != "hist_mean"]
    mm = cfg["experiments"]["macro_models"]
    r1, r1f = r2_grid(rep, "us", ym, "yields")
    rep.save_table(r1, "R1_us_r2oos_yields", "Table R1. US out-of-sample R2 (%) vs historical mean, yields-only "
                   "predictors, 1990:01-2018:12 realisations. Clark-West: *** 1%, ** 5%, * 10% (NW 12 lags).", md=r1f)
    r2, r2f = r2_grid(rep, "us", mm, "macro")
    rep.save_table(r2, "R2_us_r2oos_macro", "Table R2. US out-of-sample R2 (%), forward rates + FRED-MD macro "
                   "(2019-01 vintage).", md=r2f)

    # R3 fidelity: ours next to the paper's values (filled in config/paper_values.yaml from the PDF)
    pv_path = ROOT / "config" / "paper_values.yaml"
    pv = yaml.safe_load(pv_path.read_text()) if pv_path.exists() else {}
    rows = []
    for pred, tab in (("yields", r1), ("macro", r2)):
        for model, vals in (pv.get(pred) or {}).items():
            for mat, paper in (vals or {}).items():
                col = f"{mat}y" if mat != "EW" else "EW"
                ours = tab.loc[NAMES[model], col] if NAMES.get(model) in tab.index and col in tab else np.nan
                rows.append({"predictors": pred, "model": NAMES.get(model, model), "maturity": col,
                             "ours_r2_pct": ours, "paper_r2_pct": paper,
                             "difference_pp": ours - paper if paper is not None else np.nan})
    r3 = pd.DataFrame(rows)
    if not r3.empty:
        rep.save_table(r3.set_index(["predictors", "model", "maturity"]), "R3_replication_fidelity",
                       "Table R3. Replication fidelity: our R2_oos (%) next to the paper's reported value "
                       "(Bianchi, Buechner & Tamoni 2021, Tables 1-2) and the difference in percentage points.")

    # pick best models (EW portfolio R2) for DM, CER, strategy
    best = {
        "lin": best_of(r1, [m for m in ym if FAMILY.get(m) == "lin" and m != "cp"]),
        "tree": best_of(pd.concat([r1, r2]), ["gbrt", "rf", "ert"]),
        "nn_y": best_of(r1, [m for m in ym if m.startswith("nn")]),
        "nn_m": best_of(r2, [m for m in mm if m.startswith("nn")]),
    }
    pred_of = lambda m, fam: "macro" if fam in ("nn_m",) else "yields"  # noqa: E731
    tree_pred = "macro" if best["tree"] and NAMES[best["tree"]] in r2.index and (
        NAMES[best["tree"]] not in r1.index or r2.loc[NAMES[best["tree"]], "EW"] > r1.loc[NAMES[best["tree"]], "EW"]) else "yields"
    sel = {"Cochrane-Piazzesi": ("cp", "yields")}
    if best["lin"]:
        sel[f"Best linear: {NAMES[best['lin']]}"] = (best["lin"], "yields")
    if best["tree"]:
        sel[f"Best tree: {NAMES[best['tree']]} ({tree_pred})"] = (best["tree"], tree_pred)
    if best["nn_y"]:
        sel[f"Best NN yields: {NAMES[best['nn_y']]}"] = (best["nn_y"], pred_of(best["nn_y"], "nn_y"))
    if best["nn_m"]:
        sel[f"Best NN macro: {NAMES[best['nn_m']]}"] = (best["nn_m"], "macro")
    fcs = {k: rep.fc("us", m, p) for k, (m, p) in sel.items()}
    fcs = {k: v for k, v in fcs.items() if v is not None}
    for mat in (10, 0):
        dm = dm_matrix(fcs, mat, rep.lags)
        rep.save_table(dm, f"DM_us_{'EW' if mat == 0 else f'{mat}y'}",
                       f"Diebold-Mariano statistics, US, {'EW portfolio' if mat == 0 else f'{mat}-year bond'}: "
                       "row vs column, positive = row more accurate (HAC 12 lags).")

    # CER gains for all models
    ds = load_dataset("us_rep", cfg["paths"]["processed"])
    eco = cfg["economic"]
    allf = {f"{NAMES[m]} [{p}]": rep.fc("us", m, p) for p, ms in (("yields", ym), ("macro", mm)) for m in ms}
    allf = {k: v for k, v in allf.items() if v is not None}
    cer = cer_table(allf, ds.rx, ds.yields[1], rep.ew, eco["gamma"], tuple(eco["weight_bounds"]),
                    eco["ewma_alpha"], rep.lags)
    cer_num = cer.pivot(index="model", columns="maturity", values="cer_gain_pct")
    cer_p = cer.pivot(index="model", columns="maturity", values="dm_p")
    keep = [c for c in [*rep.rep, 0] if c in cer_num.columns]
    cer_fmt = pd.DataFrame({("EW" if c == 0 else f"{c}y"): [f"{v:.2f}{stars(p)}" for v, p in zip(cer_num[c], cer_p[c])]
                            for c in keep}, index=cer_num.index)
    rep.save_table(cer_num[keep].rename(columns=lambda c: "EW" if c == 0 else f"{c}y"), "CER_us",
                   f"Annualised CER gains (%) vs EH, mean-variance investor, gamma = {eco['gamma']}, weights in "
                   "[-1, 2], EWMA variance (alpha = 0.05). Stars: HAC test on utility differences.", md=cer_fmt)

    # strategies
    strat_models = {k: v for k, v in fcs.items()}
    for mat in (cfg["economic"]["strategy_maturity"], 0):
        st = strategy_table(strat_models, ds.rx, ds.rxm, mat, eco["gamma"], tuple(eco["weight_bounds"]),
                            eco["ewma_alpha"], eco["tc_bps"], rep.ew).set_index("strategy")
        lab = "EW" if mat == 0 else f"{mat}y"
        rep.save_table(st.round(3), f"strategy_us_{lab}", f"Timing strategy, US {lab}: 12 staggered tranches, "
                       "monthly returns 1990-2018; Sharpe gross and net of 2/5/10 bp per unit traded.")

    # figures
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, (k, f) in enumerate(fcs.items()):
        s = cssed(f, 10)
        ax.plot(s.index, s.values, color=C[i % len(C)], label=k.split(": ")[-1], lw=1.6)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("Cumulative SSE(hist. mean) - SSE(model)")
    ax.set_title("US 10-year bond: when do the models beat the historical mean?", loc="left", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    _shade(ax, recession_mask(pd.date_range("1989-01-31", "2019-12-31", freq="ME"), "us"))
    rep.save_fig(fig, "fig_cssed_us_10y", "Cumulative squared-error difference vs the historical mean, US 10-year "
                 "bond (rising = model better). Shaded: NBER recessions.")

    if best["nn_m"]:
        f = rep.fc("us", best["nn_m"], "macro")
        g = f[f["maturity"] == 10].set_index("origin")
        cp = rep.fc("us", "cp", "yields")
        c10 = cp[cp["maturity"] == 10].set_index("origin")
        fig, ax = plt.subplots(figsize=(7.5, 4))
        ax.plot(g.index, 100 * g["forecast"], color=C[0], label=NAMES[best["nn_m"]])
        ax.plot(c10.index, 100 * c10["forecast"], color=C[1], label="Cochrane-Piazzesi", lw=1.4)
        ax.plot(g.index, 100 * g["benchmark_forecast"], color=INK2, lw=1, ls="--", label="Historical mean")
        _shade(ax, recession_mask(g.index, "us"))
        ax.set_ylabel("Expected 1-year excess return, 10y bond (%)")
        ax.set_title("Forecast 10-year bond risk premium, out of sample", loc="left", fontsize=11)
        ax.legend(fontsize=8)
        rep.save_fig(fig, "fig_risk_premium_10y_us", "Out-of-sample 10-year risk-premium forecasts: best macro NN vs "
                     "Cochrane-Piazzesi and the historical mean. Shaded: NBER recessions.")

        fig, ax = plt.subplots(figsize=(7.5, 4))
        for i, (k, f2) in enumerate(list(fcs.items())):
            r = strategy_returns(f2, ds.rx, ds.rxm, 10, eco["gamma"], tuple(eco["weight_bounds"]), eco["ewma_alpha"])
            ax.plot(r.index, 100 * r.cumsum(), color=C[i % len(C)], label=k.split(": ")[-1], lw=1.4)
        bh = ds.rxm[10].loc[r.index]
        ax.plot(bh.index, 100 * bh.cumsum(), color=INK2, lw=1, ls="--", label="Buy & hold 10y")
        ax.set_ylabel("Cumulative log excess return (%)")
        ax.set_title("10-year bond timing strategies (gross)", loc="left", fontsize=11)
        ax.legend(fontsize=8)
        rep.save_fig(fig, "fig_cum_strategy_us_10y", "Cumulative excess returns of the staggered 10-year timing "
                     "strategies, gross of costs.")

    # talk figure: R2 on the EW portfolio, yields vs macro
    talk = pd.concat([r1["EW"].rename("Yields only"), r2["EW"].rename("Yields + macro")], axis=1)
    talk = talk.drop(index=[i for i in talk.index if i.startswith("PCR (5") or i.startswith("PCR (10")], errors="ignore")
    order = talk.max(axis=1).sort_values().index
    talk = talk.loc[order]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    y = np.arange(len(talk))
    ax.barh(y - 0.2, talk["Yields only"].fillna(0), height=0.38, color=C[0], label="Yields only")
    ax.barh(y + 0.2, talk["Yields + macro"].fillna(0), height=0.38, color=C[1], label="Yields + macro")
    ax.set_yticks(y, talk.index, fontsize=11)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Out-of-sample R² (%), equal-weighted bond portfolio", fontsize=11)
    ax.set_title("Machine learning vs simpler forecasts, US 1990-2018", loc="left", fontsize=13)
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(axis="y", visible=False)
    rep.save_fig(fig, "fig_talk_r2_us", "TALK FIGURE. Out-of-sample R2 (%) of each model for the equal-weighted "
                 "bond portfolio, yields-only vs yields + macro.")

    # importance. Main figure: random forest (permutation + SHAP). The group-ensemble NN's
    # permutation importance is reported in its table only: it is dominated by one extreme
    # observation (NONBORRES, Feb 2008, several hundred training standard deviations), so
    # permuting the money & credit group moves that outlier into other months and the drop in
    # R2 measures sensitivity to the outlier rather than predictive content.
    rf_path, shap_path = rep.tables / "importance_rf_us.csv", rep.tables / "shap_rf_us.csv"
    if rf_path.exists():
        rf = pd.read_csv(rf_path).sort_values("importance_r2_drop")
        ncols = 2 if shap_path.exists() else 1
        fig, axes = plt.subplots(1, ncols, figsize=(9, 4), sharey=True)
        axes = np.atleast_1d(axes)
        axes[0].barh(rf["group"], 100 * rf["importance_r2_drop"], color=C[1], height=0.6)
        axes[0].set_xlabel("Drop in OOS R² (pp) when permuted")
        axes[0].set_title("Permutation importance", loc="left", fontsize=10)
        if ncols == 2:
            sh = pd.read_csv(shap_path).set_index("group").reindex(rf["group"])
            axes[1].barh(rf["group"], sh["mean_abs_shap"].values, color=C[0], height=0.6)
            axes[1].set_xlabel("Mean |SHAP| (standardised return units)")
            axes[1].set_title("SHAP, last re-estimation", loc="left", fontsize=10)
        fig.suptitle("Which information drives the random forest's forecasts? (US, yields + macro)",
                     x=0.01, ha="left", fontsize=11)
        rep.save_fig(fig, "fig_importance_groups_us", "Random forest (yields + macro, US): out-of-sample permutation "
                     "importance by group and mean |SHAP| by group at the last re-estimation. The NN group "
                     "ensemble's importance is in its table only (dominated by the NONBORRES 2008 outlier, see "
                     "docs/DECISIONS.md).")
        rep.captions.append(("tables/importance_rf_us.csv", "Permutation importance by group, random forest (US)."))
        if shap_path.exists():
            rep.captions.append(("tables/shap_rf_us.csv", "Mean |SHAP| by group, random forest, last re-estimation (US)."))
    if (rep.tables / "importance_nn_group_ens_us.csv").exists():
        rep.captions.append(("tables/importance_nn_group_ens_us.csv", "Permutation importance by group, NN group "
                             "ensemble (US). CAUTION: dominated by one outlier (NONBORRES, Feb 2008); see DECISIONS."))

    # recession vs expansion
    rows = []
    for k, f in fcs.items():
        for state, flag in (("Recession", True), ("Expansion", False)):
            idx = pd.date_range("1989-01-31", "2019-12-31", freq="ME")
            mask = recession_mask(idx, "us") == flag
            ev = evaluate_forecasts(f, rep.lags, mask=mask)
            if not ev.empty and 0 in set(ev["maturity"]):
                ev = ev.set_index("maturity")
                rows.append({"model": k, "state": state, "r2_oos_EW_pct": 100 * ev.loc[0, "r2_oos"],
                             "r2_oos_10y_pct": 100 * ev.loc[10, "r2_oos"], "n_months": ev.loc[0, "n_oos"]})
    if rows:
        rep.save_table(pd.DataFrame(rows).set_index(["model", "state"]).round(2), "us_recession_expansion",
                       "Error analysis: R2_oos (%) in NBER recessions vs expansions (realisation month).")

    rep.facts.update({"us_r1": r1, "us_r2": r2, "us_best": best, "us_cer": cer_num, "us_sel": sel})
    return best


def _shade(ax, mask: pd.Series) -> None:
    """Shade recession months on a time-series axis."""
    on = mask.astype(int).diff().fillna(mask.astype(int))
    starts, ends = mask.index[on == 1], mask.index[on == -1]
    for i, s in enumerate(starts):
        e = ends[ends > s][0] if (ends > s).any() else mask.index[-1]
        ax.axvspan(s, e, color="#d9d9d9", alpha=0.6, lw=0)


def us_extension(rep: Reporter) -> None:
    """US sample extended past the paper: full OOS and 2019-latest."""
    cfg = rep.cfg
    models_y = [m for m in cfg["experiments"]["extension_models"] if not m.startswith("nn_group") and m != "hist_mean"]
    post = cfg["samples"]["us_extended"]["post_paper_first_realisation"]
    full_y, full_yf = r2_grid(rep, "usext", models_y, "yields")
    post_y, post_yf = r2_grid(rep, "usext", models_y, "yields", start=post)
    full_m, full_mf = r2_grid(rep, "usext", ["enet", "rf", "nn_group_ens"], "macro")
    post_m, post_mf = r2_grid(rep, "usext", ["enet", "rf", "nn_group_ens"], "macro", start=post)
    full = pd.concat([full_yf.add_suffix(""), full_mf.rename(index=lambda i: i + " [macro]")])
    pst = pd.concat([post_yf, post_mf.rename(index=lambda i: i + " [macro]")])
    num_full = pd.concat([full_y, full_m.rename(index=lambda i: i + " [macro]")])
    num_post = pd.concat([post_y, post_m.rename(index=lambda i: i + " [macro]")])
    rep.save_table(num_full, "EXT_us_full_r2oos", "US extended sample: R2_oos (%), realisations 1990-latest "
                   "(current FRED-MD).", md=full)
    rep.save_table(num_post, "EXT_us_post2018_r2oos", f"US post-publication window: R2_oos (%) for returns realised "
                   f"{post} to latest (includes the 2022 rate shock). Low power: few non-overlapping years.", md=pst)
    ds = load_dataset("us_ext", cfg["paths"]["processed"])
    eco = cfg["economic"]
    fcs = {NAMES[m]: rep.fc("usext", m, "yields") for m in models_y}
    fcs.update({NAMES[m] + " [macro]": rep.fc("usext", m, "macro") for m in ("enet", "rf", "nn_group_ens")})
    fcs = {k: v for k, v in fcs.items() if v is not None}
    post_fcs = {k: v[(v["origin"].dt.to_period("M") + 12).dt.to_timestamp("M") >= pd.Timestamp(post)] for k, v in fcs.items()}
    cer = cer_table(post_fcs, ds.rx, ds.yields[1], rep.ew, eco["gamma"], tuple(eco["weight_bounds"]), eco["ewma_alpha"])
    rep.save_table(cer.pivot(index="model", columns="maturity", values="cer_gain_pct").round(2), "EXT_us_post2018_cer",
                   "US post-publication window: annualised CER gains (%) vs EH, gamma = 5.")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, (k, f) in enumerate(fcs.items()):
        s = cssed(f, 10)
        s = s[s.index >= pd.Timestamp("2015-01-01")]
        ax.plot(s.index, s.values - s.iloc[0], color=C[i % len(C)], label=k, lw=1.4)
    ax.axvline(pd.Timestamp(post), color=INK, lw=0.8, ls=":")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title("US 10-year bond after the paper's sample (2015 = 0)", loc="left", fontsize=11)
    ax.set_ylabel("Cumulative SSE(hist. mean) - SSE(model)")
    ax.legend(fontsize=7, ncol=2)
    rep.save_fig(fig, "fig_cssed_us_post2018", "CSSED for the US 10-year bond from 2015; dotted line: end of the paper's sample.")
    rep.facts.update({"ext_post_y": post_y, "ext_post_m": post_m, "ext_full_y": full_y, "ext_full_m": full_m})


def germany(rep: Reporter) -> None:
    """German yields-only, cross-market transfer, macro-augmented and sub-period tables."""
    cfg = rep.cfg
    ym = [m for m in cfg["experiments"]["yields_models"] if m != "hist_mean"]
    de, def_ = r2_grid(rep, "de", ym, "yields")
    rep.save_table(de, "DE_r2oos_yields", "Germany (Bundesbank zero curve): R2_oos (%), forward rates only, "
                   "realisations 1990-latest.", md=def_)
    rows, fmts = [], []
    for mk, lab in (("us2de", "Trained on US -> forecast Germany"), ("de2us", "Trained on Germany -> forecast US")):
        t, tf = r2_grid(rep, mk, ["cp", "pcr3", "enet", "nn_1l"], "yields")
        rows.append(t.rename(index=lambda i: f"{lab}: {i}"))
        fmts.append(tf.rename(index=lambda i: f"{lab}: {i}"))
    if rows:
        rep.save_table(pd.concat(rows), "DE_cross_market", "Cross-market transfer: models estimated on one market's "
                       "forward rates and excess returns, applied to the other market's forward rates. R2_oos (%) vs "
                       "the target market's own historical mean.", md=pd.concat(fmts))
    dm, dmf = r2_grid(rep, "demac", ["cp", "pcr3", "nn_1l"], "yields")
    dm2, dmf2 = r2_grid(rep, "demac", ["enet", "rf", "nn_group_ens_small"], "macro")
    if not dm.empty or not dm2.empty:
        num = pd.concat([dm, dm2.rename(index=lambda i: i + " [EA-MD-QD macro]")])
        fmt = pd.concat([dmf, dmf2.rename(index=lambda i: i + " [EA-MD-QD macro]")])
        fmt["n_oos"] = num["n_oos"].astype("Int64").astype(str)
        fmt["n_train_first"] = num["n_train_first"].astype("Int64").astype(str)
        rep.save_table(num, "DE_macro_short_sample", "Germany with EA-MD-QD macro (short sample). n_train_first = "
                       "training observations at the first forecast. LOW STATISTICAL POWER.", md=fmt)
    du, duf = r2_grid(rep, "deusmac", ["enet", "rf", "nn_group_ens"], "macro")
    if not du.empty:
        rep.save_table(du, "DE_usmacro_proxy", "Germany, forward rates + US FRED-MD as a global macro proxy "
                       "(long sample).", md=duf)
    # sub-periods for Germany (regimes)
    sub = []
    for name, (a, b) in {"1990-1998 (Bundesbank)": ("1990-01", "1998-12"), "1999-2013 (ECB, pre-negative)": ("1999-01", "2013-12"),
                         "2014-2021 (negative rates/QE)": ("2014-01", "2021-12"), "2022-latest (tightening)": ("2022-01", "2100-12")}.items():
        t, _ = r2_grid(rep, "de", ["cp", "pcr3", "enet", "rf", "nn_1l"], "yields", start=a, end=b)
        if not t.empty:
            sub.append(t[["EW", "10y", "n_oos"]].assign(period=name))
    if sub:
        rep.save_table(pd.concat(sub).reset_index().rename(columns={"index": "model"}).set_index(["period", "model"]),
                       "DE_subperiods", "Germany sub-periods (monetary regimes): R2_oos (%), EW portfolio and 10y.",
                       robustness=True)
    if not de.empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        us = rep.facts.get("us_r1")
        d = de["EW"].sort_values()
        y = np.arange(len(d))
        ax.barh(y + 0.2, d.values, height=0.38, color=C[2], label="Germany")
        if us is not None:
            ax.barh(y - 0.2, us["EW"].reindex(d.index).fillna(0).values, height=0.38, color=C[0], label="US")
        ax.set_yticks(y, d.index)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlabel("Out-of-sample R² (%), EW bond portfolio, yields only")
        ax.set_title("Does bond-return predictability travel to Bunds?", loc="left", fontsize=12)
        ax.legend()
        ax.grid(axis="y", visible=False)
        rep.save_fig(fig, "fig_talk_de_vs_us", "TALK FIGURE. Yields-only R2_oos (%) for the EW portfolio: Germany vs US.")
        eco = cfg["economic"]
        ds = load_dataset("de_yields", cfg["paths"]["processed"])
        fcs = {NAMES[m]: rep.fc("de", m, "yields") for m in ["cp", "pcr3", "enet", "rf", "nn_1l", "nn_2l"]}
        fcs = {k: v for k, v in fcs.items() if v is not None}
        cer = cer_table(fcs, ds.rx, ds.yields[1], rep.ew, eco["gamma"], tuple(eco["weight_bounds"]), eco["ewma_alpha"])
        rep.save_table(cer.pivot(index="model", columns="maturity", values="cer_gain_pct").round(2), "DE_cer",
                       "Germany: annualised CER gains (%) vs EH, gamma = 5.")
        st = strategy_table(fcs, ds.rx, ds.rxm, 10, eco["gamma"], tuple(eco["weight_bounds"]), eco["ewma_alpha"],
                            eco["tc_bps"], rep.ew).set_index("strategy")
        rep.save_table(st.round(3), "strategy_de_10y", "Germany 10-year Bund timing strategy (staggered tranches).")
    rep.facts.update({"de_r1": de, "de_macro": dm2 if not dm2.empty else None, "de_usmacro": du})


def robustness(rep: Reporter) -> None:
    """Robustness tables in results/robustness/."""
    cfg = rep.cfg
    eco = cfg["economic"]
    keys = ["cp", "pcr3", "enet", "rf", "nn_1l", "nn_group_ens"]
    # sub-periods (US, extended sample so 2019-latest is included)
    sub = []
    for name, (a, b) in cfg["samples"]["subperiods"].items():
        ty, _ = r2_grid(rep, "usext", [k for k in keys if k != "nn_group_ens"], "yields", start=a, end=b)
        tm, _ = r2_grid(rep, "usext", ["enet", "rf", "nn_group_ens"], "macro", start=a, end=b)
        t = pd.concat([ty, tm.rename(index=lambda i: i + " [macro]")])
        if not t.empty:
            sub.append(t[["2y", "5y", "10y", "EW", "n_oos"]].assign(period=name))
    if sub:
        rep.save_table(pd.concat(sub).reset_index().rename(columns={"index": "model"}).set_index(["period", "model"]),
                       "us_subperiods", "US sub-periods: R2_oos (%) by realisation window.", robustness=True)
    # refit frequency
    a, _ = r2_grid(rep, "us", ["ridge"], "yields", tag="_refit1")
    b, _ = r2_grid(rep, "us", ["ridge"], "yields", tag="_refit12")
    if not a.empty and not b.empty:
        rep.save_table(pd.concat([a.rename(index=lambda i: i + " monthly refit"), b.rename(index=lambda i: i + " annual refit")]),
                       "refit_frequency", "Refit frequency: ridge (yields) re-estimated every month vs every 12 months.",
                       robustness=True)
    # NN seeds
    rows = []
    for m, p in (("nn_1l", "yields"), ("nn_2l", "yields"), ("nn_3l", "yields"), ("nn_group_ens", "macro")):
        for col, lab in (("forecast_s1", "1 seed"), ("forecast_s5", "5 seeds"), ("forecast", f"{cfg['models']['nn']['seeds']} seeds")):
            t, _ = r2_grid(rep, "us", [m], p, col=col)
            if not t.empty:
                rows.append(t.rename(index=lambda i: f"{i} - {lab}"))
    if rows:
        rep.save_table(pd.concat(rows), "nn_seeds", "Seed averaging: R2_oos (%) with 1, 5 and all seeds averaged.",
                       robustness=True)
    # macro lag
    rows = []
    for m in ("enet", "nn_group_ens"):
        for tag, lab in (("", "as published"), ("_lag1", "lagged 1 month")):
            t, _ = r2_grid(rep, "us", [m], "macro", tag=tag)
            if not t.empty:
                rows.append(t.rename(index=lambda i: f"{i} - macro {lab}"))
    if rows:
        rep.save_table(pd.concat(rows), "macro_lag", "Macro release timing: macro predictors lagged by one month.",
                       robustness=True)
    # yield source
    a, _ = r2_grid(rep, "us", ["cp", "pcr3", "enet", "nn_1l"], "yields")
    b, _ = r2_grid(rep, "usgsw", ["cp", "pcr3", "enet", "nn_1l"], "yields")
    c, _ = r2_grid(rep, "usgsw", ["nn_group_ens"], "macro")
    src = (ROOT / "data" / "processed" / "us_yield_source.txt")
    main_src = src.read_text().strip() if src.exists() else "?"
    if not b.empty:
        rep.save_table(pd.concat([a.rename(index=lambda i: f"{i} - {main_src}"), b.rename(index=lambda i: f"{i} - GSW"),
                                  c.rename(index=lambda i: f"{i} [macro] - GSW")]), "yield_source",
                       "Yield source: main US curve vs Gurkaynak-Sack-Wright.", robustness=True)
    # rolling window
    a, _ = r2_grid(rep, "us", ["cp", "pcr3", "enet", "nn_1l"], "yields", tag="_roll20")
    if not a.empty:
        b, _ = r2_grid(rep, "us", ["cp", "pcr3", "enet", "nn_1l"], "yields")
        rep.save_table(pd.concat([b.rename(index=lambda i: f"{i} - expanding"), a.rename(index=lambda i: f"{i} - rolling 20y")]),
                       "rolling_window", "Expanding vs 20-year rolling estimation window.", robustness=True)
    # main networks with BBT's own training settings (stage I)
    parts = []
    for pred, base in (("macro", "nn_group_ens"), ("yields", "nn_1l")):
        a, _ = r2_grid(rep, "us", [f"{base}_bbt"], pred)
        b, _ = r2_grid(rep, "us", [base], pred)
        if a.empty or b.empty:
            continue
        parts += [b.rename(index=lambda i, p=pred: f"{i} [{p}] - our settings (Adam, annual refit)"),
                  a.rename(index=lambda i, p=pred: f"{i} [{p}] - BBT settings (SGD+Nesterov, batch norm, monthly refit)")]
    if parts:
        rep.save_table(pd.concat(parts), "nn_bbt_training",
                       "Main networks re-estimated with the paper's own training settings: SGD with Nesterov "
                       "momentum, batch normalisation after the last ReLU layer, up to 1000 epochs, weights "
                       "re-estimated every month, hyperparameters re-tuned every 5 years (BBT App. E.4, Table F.1). "
                       "R2_oos (%), 1990:01-2018:12 realisations.", robustness=True)
    # look-ahead diagnostic (stage H)
    parts = []
    for pred, models in (("yields", ["pcr3", "enet", "rf", "nn_1l"]), ("macro", ["rf", "nn_group_ens"])):
        a, _ = r2_grid(rep, "us", models, pred, tag="_lookahead")
        if a.empty:
            continue
        b, _ = r2_grid(rep, "us", models, pred)
        parts += [b.rename(index=lambda i, p=pred: f"{i} [{p}] - no look-ahead (main)"),
                  a.rename(index=lambda i, p=pred: f"{i} [{p}] - WITH look-ahead")]
    if parts:
        rep.save_table(pd.concat(parts), "lookahead_diagnostic",
                       "DIAGNOSTIC. R2_oos (%) when models are (wrongly) trained on 12-month targets that are not "
                       "yet realised at the forecast origin and without the embargo, next to the main, leak-free "
                       "results. Measures how much an overlapping-target look-ahead would inflate R2_oos.",
                       robustness=True)
    # gamma grid
    ds = load_dataset("us_rep", cfg["paths"]["processed"])
    sel = rep.facts.get("us_sel", {})
    fcs = {k: rep.fc("us", m, p) for k, (m, p) in sel.items()}
    fcs = {k: v for k, v in fcs.items() if v is not None}
    rows = []
    for g in eco["gamma_grid"]:
        cer = cer_table(fcs, ds.rx, ds.yields[1], rep.ew, g, tuple(eco["weight_bounds"]), eco["ewma_alpha"])
        rows.append(cer[cer["maturity"].isin([10, 0])].assign(gamma=g))
    if rows:
        t = pd.concat(rows).pivot_table(index=["model", "gamma"], columns="maturity", values="cer_gain_pct")
        rep.save_table(t.rename(columns=lambda c: "EW" if c == 0 else f"{c}y").round(2), "cer_gamma",
                       "CER gains (%) for risk aversion 3, 5, 10.", robustness=True)


def write_summary(rep: Reporter, runtime: dict) -> None:
    """Write results/RESULTS_SUMMARY.md: auto-generated facts + map of every output file."""
    cfg = rep.cfg
    proc = Path(cfg["paths"]["processed"])
    lines = ["# Results summary", "",
             f"_Auto-generated by `src/report.py` (fast_mode = {cfg['fast_mode']}). Every number below is read from a "
             "file in `results/`; the narrative sections at the end are written by hand after the run._", "",
             "## 1. Samples", "", "| Dataset | First month | Last month | Months | Macro series | First OOS origin | OOS origins |",
             "|---|---|---|---|---|---|---|"]
    for key, market in (("us_rep", "us"), ("us_ext", "usext"), ("us_gsw", "usgsw"), ("de_yields", "de"), ("de", "demac"), ("de_usmacro", "deusmac")):
        if not (proc / f"{key}_fwd.parquet").exists():
            continue
        ds = load_dataset(key, proc)
        nm = ds.macro.shape[1] if ds.macro is not None else 0
        f = None
        for m in ("cp", "enet", "nn_group_ens"):
            f = f if f is not None else (rep.fc(market, m, "yields") if m == "cp" else rep.fc(market, m, "macro"))
        first = f["origin"].min().strftime("%Y-%m") if f is not None else "-"
        n_o = f["origin"].nunique() if f is not None else "-"
        lines.append(f"| {key} | {ds.yields.index[0]:%Y-%m} | {ds.yields.index[-1]:%Y-%m} | {len(ds.yields)} | {nm} | {first} | {n_o} |")
    src = proc / "us_yield_source.txt"
    lines += ["", f"US yield source used: **{src.read_text().strip() if src.exists() else '?'}**. "
              "Predictors: 10 forward rates (yields-only) or 10 forwards + the macro panel.", ""]

    def top(tab, n=3, col="EW"):
        if tab is None or tab.empty or col not in tab:
            return "n/a"
        t = tab[col].sort_values(ascending=False).head(n)
        return ", ".join(f"{i} {v:.1f}%" for i, v in t.items())

    lines += ["## 2. Headline out-of-sample R² (EW bond portfolio)", "",
              f"- US, yields only (Table R1): top models {top(rep.facts.get('us_r1'))}.",
              f"- US, yields + macro (Table R2): top models {top(rep.facts.get('us_r2'))}.",
              f"- US, 2y / 5y / 10y for the best macro NN: " + _mats(rep.facts.get("us_r2"), rep.facts.get("us_best", {}).get("nn_m")),
              f"- US post-2018 (yields): {top(rep.facts.get('ext_post_y'))}; (macro): {top(rep.facts.get('ext_post_m'))}.",
              f"- Germany, yields only: {top(rep.facts.get('de_r1'))}.",
              f"- Germany + EA-MD-QD macro (short sample): {top(rep.facts.get('de_macro'))}.",
              f"- Germany + US macro proxy: {top(rep.facts.get('de_usmacro'))}.", ""]
    cer = rep.facts.get("us_cer")
    if cer is not None and 0 in cer:
        t = cer[0].sort_values(ascending=False).head(5)
        lines += ["## 3. Economic value (US, EW portfolio, CER gain vs EH, % p.a.)", "",
                  *[f"- {i}: {v:.2f}" for i, v in t.items()], "",
                  "Strategy metrics (Sharpe gross/net, max drawdown, turnover) are in `tables/strategy_us_10y.md` and "
                  "`tables/strategy_us_EW.md`.", ""]
    imp = rep.tables / "importance_rf_us.csv"
    if imp.exists():
        t = pd.read_csv(imp).head(4)
        lines += ["## 4. Most important predictor groups (random forest, OOS permutation)", "",
                  "_The NN group ensemble's permutation importance is not used: it is dominated by one outlier "
                  "(NONBORRES, Feb 2008); see `docs/DECISIONS.md`._", "",
                  *[f"{r['rank']}. {r['group']} (R² drop {100 * r['importance_r2_drop']:.2f} pp)" for _, r in t.iterrows()], ""]
    lines += ["## 5. Runtime by stage (seconds)", "", *[f"- {k}: {v}" for k, v in runtime.items()], "",
              "## 6. Map of every table and figure", "", "| File | Caption |", "|---|---|",
              *[f"| `{f}` | {c} |" for f, c in rep.captions], ""]
    narrative = ROOT / "docs" / "RESULTS_NARRATIVE.md"
    if narrative.exists():
        lines += [narrative.read_text()]
    (Path(cfg["paths"]["results"]) / "RESULTS_SUMMARY.md").write_text("\n".join(lines))


def _mats(tab, model) -> str:
    if tab is None or model is None or NAMES.get(model) not in tab.index:
        return "n/a"
    r = tab.loc[NAMES[model]]
    return f"{NAMES[model]}: " + " / ".join(f"{r[c]:.1f}%" for c in ("2y", "5y", "10y") if c in r)


def main() -> None:
    """Command-line entry point: ``python -m src.report``."""
    import argparse

    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="report on the fast_mode results")
    args = ap.parse_args()
    cfg = load_config(fast_mode=True if args.fast else None)
    rep = Reporter(cfg)
    with timed("report"):
        failed = []
        for section in (us_replication, us_extension, germany, robustness):
            try:
                section(rep)
            except Exception:  # keep going so one missing input does not block the other sections
                LOG.exception("section %s failed", section.__name__)
                failed.append(section.__name__)
    rt = Path(cfg["paths"]["results"]) / "runtime_log.json"
    write_summary(rep, json.loads(rt.read_text()) if rt.exists() else {})
    if failed:
        raise SystemExit(f"report sections failed: {failed}")


if __name__ == "__main__":
    main()
