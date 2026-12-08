"""Benchmarks and linear models.

* ``HistMean``   expectations hypothesis: constant risk premium = training mean of rx.
* ``CochranePiazzesi``  CP (2005) two-step: the CP factor is the OLS projection of the
  average excess return on the forward rates; each maturity loads on the factor.
* ``PCR``        principal-components regression on k PCs of the predictors.
* ``PLS``        partial least squares, number of components tuned on validation.
* ``Penalized``  ridge / lasso / elastic net, penalty tuned on validation per maturity.

All estimators are fitted on the training window only (the engine standardises X
with training-window moments). Targets are standardised per maturity so that the
penalty grids are scale free.
"""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

from src.models.base import ForecastModel, TargetScaler, mse


class HistMean(ForecastModel):
    """Historical-mean (EH) benchmark."""

    def fit(self, Xtr, Ytr, Xva, Yva, refit_on_full=True, **kw):
        Y = np.vstack([Ytr, Yva]) if refit_on_full else Ytr
        self.mu = Y.mean(axis=0)
        return self

    def predict(self, X):
        return np.tile(self.mu, (X.shape[0], 1))


class CochranePiazzesi(ForecastModel):
    """Cochrane-Piazzesi (2005) single-factor model on the forward rates."""

    def fit(self, Xtr, Ytr, Xva, Yva, refit_on_full=True, **kw):
        X = np.vstack([Xtr, Xva]) if refit_on_full else Xtr
        Y = np.vstack([Ytr, Yva]) if refit_on_full else Ytr
        self.stage1 = LinearRegression().fit(X, Y.mean(axis=1))
        cp = self.stage1.predict(X).reshape(-1, 1)
        self.stage2 = LinearRegression().fit(cp, Y)
        return self

    def factor(self, X: np.ndarray) -> np.ndarray:
        """The CP factor gamma'f for each row of X."""
        return self.stage1.predict(X)

    def predict(self, X):
        return self.stage2.predict(self.factor(X).reshape(-1, 1))


class PCR(ForecastModel):
    """Principal-components regression with ``k`` components."""

    def __init__(self, name: str, k: int = 3, **p):
        super().__init__(name, k=k, **p)
        self.k = k

    def fit(self, Xtr, Ytr, Xva, Yva, refit_on_full=True, **kw):
        X = np.vstack([Xtr, Xva]) if refit_on_full else Xtr
        Y = np.vstack([Ytr, Yva]) if refit_on_full else Ytr
        self.pca = PCA(n_components=min(self.k, X.shape[1])).fit(X)
        self.ols = LinearRegression().fit(self.pca.transform(X), Y)
        return self

    def predict(self, X):
        return self.ols.predict(self.pca.transform(X))


class _PerMaturityTuned(ForecastModel):
    """Fit one estimator per maturity, picking hyperparameters on the validation set."""

    def grid(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    def make(self, **hp) -> Any:
        raise NotImplementedError

    def fit(self, Xtr, Ytr, Xva, Yva, refit_on_full=True, **kw):
        self.ys = TargetScaler().fit(np.vstack([Ytr, Yva]) if refit_on_full else Ytr)
        ztr, zva = self.ys.transform(Ytr), self.ys.transform(Yva)
        self.models, self.chosen = [], {}
        Xall, zall = np.vstack([Xtr, Xva]), np.vstack([ztr, zva])
        for j in range(Ytr.shape[1]):
            best, best_hp = np.inf, None
            for hp in self.grid():
                m = self.make(**hp).fit(Xtr, ztr[:, j])
                loss = mse(zva[:, j], m.predict(Xva))
                if loss < best:
                    best, best_hp = loss, hp
            self.chosen[j] = best_hp
            self.models.append(self.make(**best_hp).fit(Xall, zall[:, j]) if refit_on_full
                               else self.make(**best_hp).fit(Xtr, ztr[:, j]))
        return self

    def predict(self, X):
        z = np.column_stack([np.ravel(m.predict(X)) for m in self.models])
        return self.ys.inverse(z)


class PLS(_PerMaturityTuned):
    """Partial least squares (PLS1 per maturity), components tuned on validation."""

    def grid(self):
        return [{"n_components": k} for k in self.params["components"]]

    def make(self, n_components: int):
        return PLSRegression(n_components=n_components, scale=False)


class Penalized(_PerMaturityTuned):
    """Ridge, lasso or elastic net with the penalty tuned on validation."""

    def grid(self):
        kind = self.params["kind"]
        if kind == "ridge":
            return [{"alpha": a} for a in self.params["ridge_alphas"]]
        if kind == "lasso":
            return [{"alpha": a} for a in self.params["lasso_alphas"]]
        return [{"alpha": a, "l1_ratio": r}
                for a, r in itertools.product(self.params["lasso_alphas"], self.params["enet_l1_ratios"])]

    def make(self, **hp):
        kind = self.params["kind"]
        if kind == "ridge":
            return Ridge(**hp)
        if kind == "lasso":
            return Lasso(max_iter=20000, **hp)
        return ElasticNet(max_iter=20000, **hp)
