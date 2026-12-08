"""Common model interface used by the forecasting engine.

Every model maps a standardised predictor matrix X (n x p) to forecasts of the
excess returns of all maturities (n x m). The engine passes a chronological
train / validation split (already separated by the embargo gap); models that
have hyperparameters pick them on the validation set and, if
``refit_on_full`` is set, re-estimate on train + validation afterwards.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class TargetScaler:
    """Standardise each target column with training moments (and invert)."""

    def fit(self, y: np.ndarray) -> "TargetScaler":
        self.mu = y.mean(axis=0)
        self.sd = y.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return (y - self.mu) / self.sd

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return z * self.sd + self.mu


class ForecastModel(ABC):
    """Abstract base class for all forecasting models."""

    #: family name used for the ``refit_every`` setting (linear / trees / nn)
    family: str = "linear"
    #: True if the model needs the macro group map (group-ensemble network)
    needs_groups: bool = False

    def __init__(self, name: str, **params: Any) -> None:
        self.name = name
        self.params = params
        self.chosen: dict[str, Any] = {}

    @abstractmethod
    def fit(self, Xtr: np.ndarray, Ytr: np.ndarray, Xva: np.ndarray, Yva: np.ndarray,
            refit_on_full: bool = True, **kw: Any) -> "ForecastModel":
        """Estimate (and tune) the model."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Forecast all maturities for the rows of X (n x m)."""

    def predict_members(self, X: np.ndarray) -> np.ndarray | None:
        """Member-level forecasts (seeds x n x m) for seed-averaged models, else None."""
        return None


def mse(y: np.ndarray, f: np.ndarray) -> float:
    """Mean squared error over all entries."""
    return float(np.mean((y - f) ** 2))
