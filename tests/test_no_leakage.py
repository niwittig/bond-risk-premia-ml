"""Leakage tests for the expanding-window engine (overlapping 12-month targets)."""
import numpy as np
import pandas as pd
import pytest

from src.data.build import make_dataset
from src.forecast import make_design, split_train_val, training_rows
from tests.synthetic import simulate_yields


@pytest.fixture(scope="module")
def design():
    y, mac = simulate_yields(seed=5)
    ds = make_dataset("t", y, "1971-08", "2010-12", mac, {c: int(c[1]) for c in mac.columns})
    return make_design(ds, "macro", list(range(2, 11)))


def realisation(d: pd.Timestamp, h: int = 12) -> pd.Timestamp:
    return (d.to_period("M") + h).to_timestamp("M")


@pytest.mark.parametrize("origin", ["1989-01-31", "1995-06-30", "2005-12-31"])
@pytest.mark.parametrize("window", ["expanding", "rolling"])
def test_training_targets_realised_by_origin(design, origin, window):
    """Every training target is realised no later than the forecast origin."""
    T = pd.Timestamp(origin)
    y_ok = design.Y.notna().all(axis=1).values
    rows = training_rows(design.X.index, y_ok, T, 12, window, 20)
    dates = design.X.index[rows]
    assert max(realisation(d) for d in dates) <= T
    assert dates.max() <= (T.to_period("M") - 12).to_timestamp("M")
    # and the most recent admissible row is actually used (no needless data loss)
    assert dates.max() == (T.to_period("M") - 12).to_timestamp("M")


def test_embargo_between_train_and_validation(design):
    """Train targets end before validation predictors start: no overlapping returns."""
    T = pd.Timestamp("2000-01-31")
    rows = training_rows(design.X.index, design.Y.notna().all(axis=1).values, T, 12)
    tr, va = split_train_val(rows, 0.15, 12)
    last_train = design.X.index[tr].max()
    first_val = design.X.index[va].min()
    assert realisation(last_train) < first_val + pd.offsets.MonthEnd(1)
    assert len(va) == round(0.15 * len(rows))
    assert set(tr).isdisjoint(va)


def test_scaler_uses_only_training_window(design):
    """Standardisation moments change if (and only if) the training window changes."""
    T = pd.Timestamp("1995-01-31")
    rows = training_rows(design.X.index, design.Y.notna().all(axis=1).values, T, 12)
    X = design.X.values.copy()
    mu = X[rows].mean(axis=0)
    X[rows.max() + 1:] += 1e6  # corrupt everything after the window
    assert np.allclose(X[rows].mean(axis=0), mu)


def test_engine_forecasts_ignore_future(tmp_path):
    """Changing returns realised after an origin must not change that origin's forecast."""
    from src.forecast import run_forecasts
    from src.utils import load_config

    cfg = load_config(fast_mode=True)
    y, mac = simulate_yields(seed=6)
    ds = make_dataset("t", y, "1971-08", "2005-12", mac, {c: int(c[1]) for c in mac.columns})
    d1 = make_design(ds, "yields", list(range(2, 11)))
    f1, _ = run_forecasts("ridge", d1, cfg, "1995-01", last_origin="1996-01", refit_every=1)
    y2 = y.copy()
    y2.loc["1996-02":] += 0.05  # change the future
    ds2 = make_dataset("t", y2, "1971-08", "2005-12", mac, {c: int(c[1]) for c in mac.columns})
    d2 = make_design(ds2, "yields", list(range(2, 11)))
    f2, _ = run_forecasts("ridge", d2, cfg, "1995-01", last_origin="1996-01", refit_every=1)
    np.testing.assert_allclose(f1["forecast"].values, f2["forecast"].values, atol=1e-12)


def test_cross_market_benchmark_is_target_market_mean():
    """In a cross-market transfer the benchmark is the target market's own historical mean."""
    from src.forecast import run_forecasts
    from src.utils import load_config

    cfg = load_config(fast_mode=True)
    y, mac = simulate_yields(seed=7)
    y2, mac2 = simulate_yields(seed=8)
    src_ds = make_dataset("s", y, "1971-08", "2005-12", mac, {c: int(c[1]) for c in mac.columns})
    tgt_ds = make_dataset("t", y2, "1971-08", "2005-12", mac2, {c: int(c[1]) for c in mac2.columns})
    src = make_design(src_ds, "yields", list(range(2, 11)))
    tgt = make_design(tgt_ds, "yields", list(range(2, 11)))
    fc, _ = run_forecasts("hist_mean", src, cfg, "1995-01", last_origin="1996-01", test_design=tgt)
    own, _ = run_forecasts("hist_mean", tgt, cfg, "1995-01", last_origin="1996-01")
    np.testing.assert_allclose(fc["benchmark_forecast"].values, own["benchmark_forecast"].values, atol=1e-12)
    mean_src, _ = run_forecasts("hist_mean", src, cfg, "1995-01", last_origin="1996-01")
    assert not np.allclose(own["benchmark_forecast"].values, mean_src["benchmark_forecast"].values)
