"""Economic value of the forecasts.

1. Certainty-equivalent return (CER) gains, as in the paper: a mean-variance investor
   with risk aversion gamma chooses each month between the n-year bond and the
   1-year risk-free bond for a 12-month holding period. The weight is

       w_t = E_t[rx_{t+12}] / (gamma * s2_t),  clipped to [-1, 2]   (BBT, Section 6.1),

   where s2_t is the exponentially weighted (alpha = 0.05) mean of the model's own
   squared forecast errors realised up to t (BBT follow Thornton & Valente 2012:
   Sigma_{t+1|t} = Var_t(rx - E_t[rx]) estimated from past forecast errors). Until 12
   out-of-sample errors are realised, the EWMA variance of the excess returns realised
   up to t is used instead. Portfolio return R_p = y_t^(1) + w_t rx_{t+12};
   CER = mean(R_p) - gamma/2 var(R_p).
   The gain is CER(model) - CER(EH benchmark), annualised, in percent; significance by a
   HAC (12 lags) test on the difference of the per-period utilities.

2. A practitioner timing strategy with 12 staggered sub-portfolios: each month a new
   tranche with weight w_t is opened and held for 12 months, so the live exposure in
   month m is W_m = mean(w_{m-11}, ..., w_m). Monthly excess returns are
   W_m * r_{m->m+1}, where r is the one-month excess return of the constant-maturity
   bond. Reported: annualised return, volatility, Sharpe, max drawdown, turnover and
   returns net of 2/5/10 bp per unit of notional traded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluate import nw_mean_test


def ewma_variance(realised_by_origin: pd.Series, horizon: int = 12, alpha: float = 0.05) -> pd.Series:
    """Variance forecast at each origin using only returns realised by that origin.

    ``realised_by_origin`` is rx indexed by origin (row s realised at s + horizon). The
    EWMA is run over realisation dates and then shifted so that the value at origin t
    uses rows s <= t - horizon only.
    """
    r = realised_by_origin.dropna()
    mu = r.expanding().mean()
    var = ((r - mu) ** 2).ewm(alpha=alpha, adjust=True).mean()
    var = var.shift(horizon)  # row s -> available at origin s + horizon
    return var.reindex(realised_by_origin.index).ffill()


def error_variance(forecast: pd.Series, realised: pd.Series, fallback: pd.Series, horizon: int = 12,
                   alpha: float = 0.05) -> pd.Series:
    """EWMA of past squared forecast errors, available at each origin (no look-ahead).

    Row s (error of the forecast made at s) is known at s + horizon. Origins before the
    first realised error use ``fallback`` (EWMA variance of realised excess returns).
    """
    e2 = ((realised - forecast) ** 2).dropna()
    v = e2.ewm(alpha=alpha, adjust=True).mean().shift(horizon)
    v = v.reindex(forecast.index)
    return v.fillna(fallback.reindex(forecast.index))


def optimal_weight(mu: np.ndarray, s2: np.ndarray, gamma: float, bounds: tuple[float, float]) -> np.ndarray:
    """Mean-variance weight on the risky bond, w = mu / (gamma s2), winsorised (BBT eq. 11)."""
    w = mu / (gamma * s2)
    return np.clip(w, bounds[0], bounds[1])


def cer_table(fcs: dict[str, pd.DataFrame], rx: pd.DataFrame, y1: pd.Series, maturities: list[int],
              gamma: float = 5, bounds=(-1.0, 2.0), alpha: float = 0.05, lags: int = 12,
              benchmark: str = "hist_mean") -> pd.DataFrame:
    """Annualised CER gains (in %) of every model vs the EH benchmark, per maturity (0 = EW portfolio)."""
    out = []
    rx = rx.copy()
    rx[0] = rx[[m for m in maturities if m in rx]].mean(axis=1)
    for mat in [*maturities, 0]:
        s2 = ewma_variance(rx[mat], 12, alpha)
        series = {}
        for name, fc in fcs.items():
            g = fc[fc["maturity"] == mat].set_index("origin").sort_index()
            fb = s2.reindex(g.index)
            for key, col in ((name, "forecast"), ("__EH__", "benchmark_forecast")):
                v = error_variance(g[col], g["realised"], fb, 12, alpha).values
                w = optimal_weight(g[col].values, v, gamma, bounds)
                series[key] = pd.Series(y1.reindex(g.index).values + w * g["realised"].values, index=g.index)
        base = series["__EH__"]
        cer_b = base.mean() - gamma / 2 * base.var()
        for name in fcs:
            rp = series[name].reindex(base.index).dropna()
            b = base.reindex(rp.index)
            cer_m = rp.mean() - gamma / 2 * rp.var()
            u_m = rp - gamma / 2 * (rp - rp.mean()) ** 2
            u_b = b - gamma / 2 * (b - b.mean()) ** 2
            t, p = nw_mean_test((u_m - u_b).values, lags) if name != benchmark else (np.nan, np.nan)
            out.append({"model": name, "maturity": mat, "cer_gain_pct": 100 * (cer_m - cer_b),
                        "dm_t": t, "dm_p": p, "cer_model_pct": 100 * cer_m, "cer_eh_pct": 100 * cer_b})
    return pd.DataFrame(out)


def max_drawdown(excess: pd.Series) -> float:
    """Maximum peak-to-trough decline of exp(cumulative log excess return), as a fraction."""
    wealth = np.exp(excess.fillna(0).cumsum())
    return float((wealth / wealth.cummax() - 1).min())


def staggered_strategy(weights: pd.Series, rxm: pd.Series, tc_bps: list[float]) -> dict[str, float]:
    """Performance of the 12-tranche overlapping strategy.

    ``weights`` are signal weights indexed by origin month; ``rxm`` are one-month excess
    returns indexed by the start month of the holding month.
    """
    W = weights.rolling(12, min_periods=12).mean().dropna()
    r = (W * rxm.reindex(W.index)).dropna()
    turn = W.diff().abs().reindex(r.index).fillna(W.abs().iloc[0])
    res = {
        "ann_return_pct": 1200 * r.mean(),
        "ann_vol_pct": 100 * np.sqrt(12) * r.std(),
        "sharpe": np.sqrt(12) * r.mean() / r.std() if r.std() > 0 else np.nan,
        "max_drawdown_pct": 100 * max_drawdown(r),
        "turnover_ann": 12 * turn.mean(),
        "avg_weight": W.mean(),
        "n_months": len(r),
    }
    for c in tc_bps:
        net = r - c / 1e4 * turn
        res[f"sharpe_net_{c:g}bp"] = np.sqrt(12) * net.mean() / net.std()
        res[f"ann_return_net_{c:g}bp_pct"] = 1200 * net.mean()
    return res


def strategy_table(fcs: dict[str, pd.DataFrame], rx: pd.DataFrame, rxm: pd.DataFrame, maturity: int,
                   gamma: float, bounds, alpha: float, tc_bps: list[float], maturities: list[int]) -> pd.DataFrame:
    """Strategy metrics for every model, the EH constant-premium rule and buy-and-hold."""
    rx, rxm = rx.copy(), rxm.copy()
    if maturity == 0:
        rx[0] = rx[maturities].mean(axis=1)
        rxm[0] = rxm[maturities].mean(axis=1)
    s2 = ewma_variance(rx[maturity], 12, alpha)
    rows = []
    first = None
    for name, fc in fcs.items():
        g = fc[fc["maturity"] == maturity].set_index("origin").sort_index()
        first = g if first is None else first
        w = pd.Series(optimal_weight(g["forecast"].values, s2.reindex(g.index).values, gamma, bounds), index=g.index)
        rows.append({"strategy": name, **staggered_strategy(w, rxm[maturity], tc_bps)})
    g = first
    w_eh = pd.Series(optimal_weight(g["benchmark_forecast"].values, s2.reindex(g.index).values, gamma, bounds), index=g.index)
    rows.append({"strategy": "EH (historical mean)", **staggered_strategy(w_eh, rxm[maturity], tc_bps)})
    rows.append({"strategy": "Buy & hold", **staggered_strategy(pd.Series(1.0, index=g.index), rxm[maturity], tc_bps)})
    return pd.DataFrame(rows)


def strategy_returns(fc: pd.DataFrame, rx: pd.DataFrame, rxm: pd.DataFrame, maturity: int, gamma: float,
                     bounds, alpha: float) -> pd.Series:
    """Monthly excess returns of the staggered strategy (for cumulative-return figures)."""
    s2 = ewma_variance(rx[maturity], 12, alpha)
    g = fc[fc["maturity"] == maturity].set_index("origin").sort_index()
    w = pd.Series(optimal_weight(g["forecast"].values, s2.reindex(g.index).values, gamma, bounds), index=g.index)
    W = w.rolling(12, min_periods=12).mean().dropna()
    return (W * rxm[maturity].reindex(W.index)).dropna()
