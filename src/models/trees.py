"""Tree ensembles: gradient-boosted trees, random forest, extremely randomised trees.

Random forests and extra trees are fitted jointly for all maturities (native
multi-output trees); boosting is fitted per maturity. Hyperparameters are tuned on
the validation set over the grids in ``config.yaml``. Trees cannot extrapolate
beyond the range of targets seen in training: a relevant limitation for the 2022
rate shock and for negative German yields (see docs/DECISIONS.md).
"""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor

from src.models.base import ForecastModel, TargetScaler, mse


def _expand(grid: dict[str, list]) -> list[dict[str, Any]]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


class TreeModel(ForecastModel):
    """Validation-tuned tree ensemble (``kind`` in {gbrt, rf, ert})."""

    family = "trees"

    def _make(self, **hp):
        seed = self.params.get("seed", 0)
        kind = self.params["kind"]
        if kind == "gbrt":
            return GradientBoostingRegressor(random_state=seed, subsample=0.8, **hp)
        cls = RandomForestRegressor if kind == "rf" else ExtraTreesRegressor
        return cls(random_state=seed, n_jobs=1, **hp)

    def fit(self, Xtr, Ytr, Xva, Yva, refit_on_full=True, **kw):
        n_jobs = self.params.get("n_jobs", -1)
        self.ys = TargetScaler().fit(np.vstack([Ytr, Yva]) if refit_on_full else Ytr)
        ztr, zva = self.ys.transform(Ytr), self.ys.transform(Yva)
        Xall, zall = np.vstack([Xtr, Xva]), np.vstack([ztr, zva])
        grid = _expand(self.params["grid"])
        if self.params["kind"] == "gbrt":
            jobs = [(j, hp) for j in range(Ytr.shape[1]) for hp in grid]

            def score(j, hp):
                m = self._make(**hp).fit(Xtr, ztr[:, j])
                return mse(zva[:, j], m.predict(Xva))

            losses = Parallel(n_jobs=n_jobs)(delayed(score)(j, hp) for j, hp in jobs)
            best = {}
            for (j, hp), loss in zip(jobs, losses):
                if j not in best or loss < best[j][0]:
                    best[j] = (loss, hp)
            self.chosen = {j: hp for j, (_, hp) in best.items()}
            Xf, zf = (Xall, zall) if refit_on_full else (Xtr, ztr)
            self.models = Parallel(n_jobs=n_jobs)(
                delayed(lambda j: self._make(**self.chosen[j]).fit(Xf, zf[:, j]))(j) for j in range(Ytr.shape[1])
            )
        else:
            def score(hp):
                m = self._make(**hp).fit(Xtr, ztr)
                return mse(zva, m.predict(Xva))

            losses = Parallel(n_jobs=n_jobs)(delayed(score)(hp) for hp in grid)
            self.chosen = grid[int(np.argmin(losses))]
            m = self._make(**self.chosen)
            m.set_params(n_jobs=n_jobs)
            self.models = [m.fit(Xall, zall) if refit_on_full else m.fit(Xtr, ztr)]
        return self

    def predict(self, X):
        if self.params["kind"] == "gbrt":
            z = np.column_stack([m.predict(X) for m in self.models])
        else:
            z = self.models[0].predict(X)
            z = z.reshape(len(X), -1)
        return self.ys.inverse(z)
