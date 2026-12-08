"""Term-structure identities and data-convention checks."""
import numpy as np
import pandas as pd
import pytest

from src.data.build import excess_returns, forward_rates, log_prices, monthly_excess_returns, transform_series
from tests.synthetic import simulate_yields


@pytest.fixture(scope="module")
def yields():
    return simulate_yields(seed=3)[0]


def test_forward_rates_sum_to_yield(yields):
    """n * y^(n) equals the sum of the one-year forwards f^(1..n)."""
    f = forward_rates(yields)
    for n in range(2, 11):
        s = f["y1"] + sum(f[f"f{k}"] for k in range(2, n + 1))
        np.testing.assert_allclose(s, n * yields[n], atol=1e-12)


def test_excess_return_definition(yields):
    """rx_{t+12}^(n) = p_{t+12}^(n-1) - p_t^(n) - y_t^(1), stored at origin t."""
    rx = excess_returns(yields)
    p = log_prices(yields)
    t = 100
    for n in (2, 5, 10):
        expected = p[n - 1].iloc[t + 12] - p[n].iloc[t] - yields[1].iloc[t]
        assert rx[n].iloc[t] == pytest.approx(expected, abs=1e-14)
    assert rx.iloc[-12:].isna().all().all()  # not yet realised at the end of the sample


def test_excess_return_equals_forward_minus_future_yield(yields):
    """Equivalent yield form: rx^(n) = n y_t^(n) - (n-1) y_{t+12}^(n-1) - y_t^(1)."""
    rx = excess_returns(yields)
    n = 4
    alt = n * yields[n] - (n - 1) * yields[n - 1].shift(-12) - yields[1]
    np.testing.assert_allclose(rx[n].dropna(), alt.dropna(), atol=1e-14)


def test_negative_yields_are_fine():
    """No logarithm of yields: negative yields give finite forwards and returns."""
    y, _ = simulate_yields(seed=4)
    y = y - 0.08
    assert (y < 0).any().any()
    assert np.isfinite(forward_rates(y).values).all()
    assert np.isfinite(excess_returns(y).dropna().values).all()
    assert np.isfinite(monthly_excess_returns(y).dropna().values).all()


def test_monthly_returns_flat_curve_zero_excess():
    """On a flat, constant curve the one-month excess return of any bond is zero."""
    idx = pd.date_range("2000-01", periods=30, freq="ME")
    y = pd.DataFrame(0.03, index=idx, columns=list(range(1, 11)))
    assert np.allclose(monthly_excess_returns(y).dropna().values, 0, atol=1e-15)


def test_tcodes():
    x = pd.Series([1.0, 2.0, 4.0, 8.0])
    assert transform_series(x, 5).iloc[-1] == pytest.approx(np.log(2))
    assert transform_series(x, 2).iloc[-1] == 4.0
    assert transform_series(x, 7).iloc[-1] == pytest.approx(0.0)
