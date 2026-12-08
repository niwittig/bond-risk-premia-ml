"""Statistical evaluation of out-of-sample forecasts.

* R2_oos (Campbell & Thompson 2008): 1 - SSE(model) / SSE(historical mean).
* Clark & West (2007) MSPE-adjusted test of H0: R2_oos <= 0 for nested models,
  one-sided, Newey-West HAC standard errors with 12 lags (overlapping returns).
* Diebold & Mariano (1995) test of equal squared-error loss, HAC with 12 lags.
* CSSED: cumulative sum of squared-error differences vs the historical mean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def nw_mean_test(d: np.ndarray, lags: int = 12) -> tuple[float, float]:
    """t-statistic of the mean of ``d`` with Newey-West (Bartlett) HAC standard errors.

    Returns (t_stat, two-sided p-value).
    """
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    res = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    t = float(res.tvalues[0])
    return t, float(2 * (1 - stats.norm.cdf(abs(t))))


def r2_oos(realised: np.ndarray, forecast: np.ndarray, benchmark: np.ndarray) -> float:
    """Out-of-sample R^2 relative to the benchmark (historical-mean) forecast."""
    e_m = realised - forecast
    e_b = realised - benchmark
    return float(1 - np.sum(e_m ** 2) / np.sum(e_b ** 2))


def clark_west(realised: np.ndarray, forecast: np.ndarray, benchmark: np.ndarray, lags: int = 12) -> tuple[float, float]:
    """Clark-West statistic and one-sided p-value (H1: the model beats the benchmark)."""
    f = (realised - benchmark) ** 2 - ((realised - forecast) ** 2 - (benchmark - forecast) ** 2)
    t, _ = nw_mean_test(f, lags)
    return t, float(1 - stats.norm.cdf(t))


def diebold_mariano(realised: np.ndarray, f1: np.ndarray, f2: np.ndarray, lags: int = 12) -> tuple[float, float]:
    """DM statistic for loss(f2) - loss(f1); positive => model 1 is more accurate. Two-sided p."""
    d = (realised - f2) ** 2 - (realised - f1) ** 2
    return nw_mean_test(d, lags)


def stars(p: float) -> str:
    """Significance stars: *** 1%, ** 5%, * 10%."""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def add_portfolio(fc: pd.DataFrame, maturities: list[int]) -> pd.DataFrame:
    """Append the equally weighted bond portfolio (average over ``maturities``) as maturity 0."""
    sub = fc[fc["maturity"].isin(maturities)]
    cols = [c for c in ("forecast", "realised", "benchmark_forecast", "forecast_s1", "forecast_s5") if c in fc]
    ew = sub.groupby("origin")[cols].mean().reset_index()
    ew["maturity"] = 0
    for c in ("n_train", "refit_origin"):
        if c in fc:
            ew[c] = sub.groupby("origin")[c].first().values
    return pd.concat([fc, ew], ignore_index=True)


def evaluate_forecasts(fc: pd.DataFrame, lags: int = 12, col: str = "forecast",
                       start: str | None = None, end: str | None = None,
                       mask: pd.Series | None = None) -> pd.DataFrame:
    """R2_oos, Clark-West t and p per maturity, optionally on a date window or boolean mask.

    The window is defined on the *realisation* date (origin + 12 months), so that a
    sub-period contains the returns realised in it.
    """
    df = fc.copy()
    df["realised_date"] = (df["origin"].dt.to_period("M") + 12).dt.to_timestamp("M")
    if start:
        df = df[df["realised_date"] >= pd.Timestamp(start)]
    if end:
        df = df[df["realised_date"] <= pd.Timestamp(end) + pd.offsets.MonthEnd(0)]
    if mask is not None:
        df = df[df["realised_date"].map(mask).fillna(False).astype(bool)]
    out = []
    for mat, g in df.groupby("maturity"):
        g = g.sort_values("origin")
        if len(g) < 24:
            continue
        r, f, b = g["realised"].values, g[col].values, g["benchmark_forecast"].values
        cw_t, cw_p = clark_west(r, f, b, lags)
        out.append({"maturity": mat, "r2_oos": r2_oos(r, f, b), "cw_t": cw_t, "cw_p": cw_p,
                    "n_oos": len(g), "n_train_first": int(g["n_train"].iloc[0]) if "n_train" in g else np.nan})
    return pd.DataFrame(out)


def cssed(fc: pd.DataFrame, maturity: int) -> pd.Series:
    """Cumulative SSE(historical mean) - SSE(model): rising = the model is winning."""
    g = fc[fc["maturity"] == maturity].sort_values("origin")
    d = (g["realised"] - g["benchmark_forecast"]) ** 2 - (g["realised"] - g["forecast"]) ** 2
    idx = (g["origin"].dt.to_period("M") + 12).dt.to_timestamp("M")
    return pd.Series(d.cumsum().values, index=idx.values)


def dm_matrix(fcs: dict[str, pd.DataFrame], maturity: int, lags: int = 12) -> pd.DataFrame:
    """Pairwise DM statistics (row model vs column model; positive = row more accurate)."""
    names = list(fcs)
    merged = None
    for n in names:
        g = fcs[n][fcs[n]["maturity"] == maturity][["origin", "realised", "forecast"]].rename(columns={"forecast": n})
        merged = g if merged is None else merged.merge(g.drop(columns="realised"), on="origin")
    mat = pd.DataFrame(index=names, columns=names, dtype=object)
    for a in names:
        for b in names:
            if a == b:
                mat.loc[a, b] = ""
                continue
            t, p = diebold_mariano(merged["realised"].values, merged[a].values, merged[b].values, lags)
            mat.loc[a, b] = f"{t:.2f}{stars(p)}"
    return mat
