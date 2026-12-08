"""Shared helpers: configuration loading, seeding, logging and stage timing."""
from __future__ import annotations

import copy
import json
import logging
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("brp")


def setup_logging(level: int = logging.INFO) -> None:
    """Configure a single console logger for the whole pipeline."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _deep_update(base: dict, upd: dict) -> dict:
    """Recursively merge ``upd`` into ``base`` (in place) and return ``base``."""
    for key, val in upd.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], val)
        else:
            base[key] = copy.deepcopy(val)
    return base


def load_config(path: str | Path | None = None, fast_mode: bool | None = None) -> dict[str, Any]:
    """Load ``config/config.yaml`` and apply the ``fast_overrides`` block if fast mode is on.

    Parameters
    ----------
    path:
        Optional path to a YAML file (default: ``config/config.yaml``).
    fast_mode:
        Overrides the ``fast_mode`` flag of the file (``None`` keeps the file value).
        The environment variable ``BRP_FAST_MODE=1`` also switches it on.
    """
    path = Path(path) if path else ROOT / "config" / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if os.environ.get("BRP_FAST_MODE") == "1":
        fast_mode = True
    if fast_mode is not None:
        cfg["fast_mode"] = bool(fast_mode)
    if cfg.get("fast_mode"):
        _deep_update(cfg, cfg.get("fast_overrides", {}))
    for key, rel in cfg["paths"].items():
        if cfg.get("fast_mode") and str(rel).startswith("results"):
            rel = "results_fast" + str(rel)[len("results"):]  # keep fast runs apart from the full results
        p = ROOT / rel
        p.mkdir(parents=True, exist_ok=True)
        cfg["paths"][key] = str(p)
    global RESULTS_DIR
    RESULTS_DIR = Path(cfg["paths"]["results"])
    return cfg


def set_global_seed(seed: int) -> None:
    """Seed python, numpy and (if installed) torch, and request deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # pragma: no cover
        pass


_TIMINGS: dict[str, float] = {}
RESULTS_DIR: Path = ROOT / "results"


@contextmanager
def timed(stage: str) -> Iterator[None]:
    """Context manager that logs and records the wall-clock runtime of a pipeline stage."""
    t0 = time.perf_counter()
    LOG.info("START %s", stage)
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        _TIMINGS[stage] = _TIMINGS.get(stage, 0.0) + dt
        LOG.info("DONE  %s in %.1f s", stage, dt)
        out = RESULTS_DIR / "runtime_log.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        prev = json.loads(out.read_text()) if out.exists() else {}
        # keep the estimation time of a stage when a later run only reused cached forecasts
        if not (stage.startswith("forecast") and _TIMINGS[stage] < 60 and stage in prev):
            prev[stage] = round(_TIMINGS[stage], 1)
        out.write_text(json.dumps(prev, indent=2))
