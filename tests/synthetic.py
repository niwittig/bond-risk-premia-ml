"""SYNTHETIC test data (never used for reported results).

Simulates a 3-factor Gaussian term structure with a time-varying risk premium and
a small grouped macro panel, and writes it in the processed-data layout so the
whole pipeline can be exercised end to end without network access.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.build import make_dataset


def simulate_yields(start: str = "1971-08", end: str = "2024-12", seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (yields n = 1..10 in decimals, macro panel with 3 groups x 4 series)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="ME")
    T = len(idx)
    level, slope, curv, macro_f = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    level[0] = 0.05
    for t in range(1, T):
        macro_f[t] = 0.9 * macro_f[t - 1] + rng.normal(0, 1)
        level[t] = 0.002 + 0.96 * level[t - 1] + rng.normal(0, 0.003)
        slope[t] = 0.95 * slope[t - 1] + 0.0004 * macro_f[t - 1] + rng.normal(0, 0.002)
        curv[t] = 0.9 * curv[t - 1] + rng.normal(0, 0.001)
    n = np.arange(1, 11)
    load_s = (1 - np.exp(-n / 3)) / (n / 3)
    y = level[:, None] - slope[:, None] * load_s + curv[:, None] * (load_s - np.exp(-n / 3)) + 0.0005 * n
    yields = pd.DataFrame(y, index=idx, columns=list(range(1, 11)))
    macro = {}
    for g in range(3):
        for j in range(4):
            sig = macro_f if g == 0 else rng.normal(0, 1, T)
            macro[f"G{g + 1}_S{j}"] = sig + rng.normal(0, 1, T)
    return yields, pd.DataFrame(macro, index=idx)


def write_synthetic(processed: Path) -> None:
    """Write all dataset keys used by the pipeline with synthetic data."""
    processed.mkdir(parents=True, exist_ok=True)
    y, mac = simulate_yields()
    groups = {c: int(c[1]) for c in mac.columns}
    make_dataset("us_rep", y, "1971-08", "2018-12", mac, groups).save(processed)
    make_dataset("us_ext", y, "1971-08", "2024-12", mac, groups).save(processed)
    yd, macd = simulate_yields("1972-09", "2024-12", seed=1)
    yd = yd - 0.03  # push German yields negative in places
    make_dataset("de_yields", yd, "1972-09", "2024-12").save(processed)
    make_dataset("de", yd, "2000-01", "2024-12", macd.loc["2000":], groups).save(processed)
    make_dataset("de_usmacro", yd, "1972-09", "2024-12", mac.loc["1972-09":], groups).save(processed)
    (processed / "us_yield_source.txt").write_text("synthetic")
