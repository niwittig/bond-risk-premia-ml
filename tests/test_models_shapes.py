"""Shape and sanity tests for every model and the evaluation code."""
import numpy as np
import pandas as pd
import pytest

from src.economic import optimal_weight, staggered_strategy
from src.evaluate import clark_west, r2_oos
from src.forecast import build_model
from src.utils import load_config

CFG = load_config(fast_mode=True)
CFG["models"]["nn"]["max_epochs"] = 20


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 22))
    B = rng.normal(size=(22, 9)) * 0.1
    Y = X @ B + 0.1 * rng.normal(size=(200, 9))
    return X, Y


@pytest.mark.parametrize("name", ["hist_mean", "cp", "pcr3", "pls", "ridge", "lasso", "enet", "gbrt", "rf", "ert",
                                  "nn_1l", "nn_2l", "nn_3l", "nn_macro_dense", "nn_group_ens", "nn_group_ens_small"])
def test_model_output_shape(data, name):
    X, Y = data
    m = build_model(name, CFG)
    groups = {1: np.arange(10, 16), 2: np.arange(16, 22)}
    m.fit(X[:150], Y[:150], X[160:], Y[160:], fwd_cols=np.arange(10), groups=groups)
    p = m.predict(X[:7])
    assert p.shape == (7, 9) and np.isfinite(p).all()


def test_linear_model_learns(data):
    X, Y = data
    m = build_model("ridge", CFG).fit(X[:150], Y[:150], X[160:180], Y[160:180])
    assert r2_oos(Y[180:, 0], m.predict(X[180:])[:, 0], np.full(20, Y[:150, 0].mean())) > 0.3


def test_group_ensemble_block_structure():
    """Each group's hidden unit only sees its own group's inputs."""
    import torch
    m = build_model("nn_group_ens", CFG)
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(120, 16)), rng.normal(size=(120, 9))
    m.fit(X[:90], Y[:90], X[100:], Y[100:], fwd_cols=np.arange(10), groups={1: np.arange(10, 13), 2: np.arange(13, 16)})
    lin = m.net.layers[1][0]
    W = (lin.W * lin.mask).detach().numpy()[0]
    assert np.all(W[:3, 1] == 0) and np.all(W[3:, 0] == 0)


def test_clark_west_detects_signal():
    rng = np.random.default_rng(2)
    f = rng.normal(size=600)
    r = f + rng.normal(size=600)
    t, p = clark_west(r, f, np.zeros(600))
    assert t > 3 and p < 0.01


def test_weights_bounded_and_strategy():
    w = optimal_weight(np.array([1.0, -1.0, 0.0]), np.array([0.01, 0.01, 0.01]), 5, (-1, 2))
    assert w.max() <= 2 and w.min() >= -1
    idx = pd.date_range("2000-01", periods=60, freq="ME")
    res = staggered_strategy(pd.Series(1.0, index=idx), pd.Series(0.001, index=idx), [5])
    assert res["turnover_ann"] < 1.0 and res["max_drawdown_pct"] == 0
