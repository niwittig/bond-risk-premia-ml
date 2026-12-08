"""Build the modelling panels from the raw files.

Outputs (``data/processed/``), one set per dataset key:

* ``{key}_yields.parquet``   continuously compounded zero yields, decimals, n = 1..10
* ``{key}_fwd.parquet``      predictors: y(1), f(2..10)
* ``{key}_rx.parquet``       targets rx_{t+12}^(n), *indexed by the origin date t*
* ``{key}_rxm.parquet``      one-month excess returns of constant-maturity bonds (strategy)
* ``{key}_macro.parquet``    transformed, balanced macro panel (if any)
* ``{key}_groups.csv``       macro series -> group id

Dataset keys:
``us_rep`` (paper sample, FRED-MD 2019-01 vintage), ``us_ext`` (to the latest month,
current FRED-MD), ``us_gsw`` (GSW yields, robustness), ``de`` (Bund yields, EA-MD-QD
Germany macro) and ``de_usmacro`` (Bund yields + FRED-MD as global macro proxy).

Formulas (Section 4 of the brief, identical to the paper):
    p_t^(n)  = -n y_t^(n)
    f_t^(n)  = p_t^(n-1) - p_t^(n)            (f^(1) = y^(1))
    rx_{t+12}^(n) = p_{t+12}^(n-1) - p_t^(n) - y_t^(1)
No logarithm of a yield is ever taken, so negative (German) yields are fine.
"""
from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.groups import GROUP_NAMES, fred_md_group, map_ea_md_qd_group
from src.utils import load_config, setup_logging

LOG = logging.getLogger("brp.build")
MATS = list(range(1, 11))


# --------------------------------------------------------------------------- #
# Term-structure algebra                                                       #
# --------------------------------------------------------------------------- #
def log_prices(yields: pd.DataFrame) -> pd.DataFrame:
    """Log zero-coupon bond prices p^(n) = -n y^(n) for integer maturities (years)."""
    return -yields * np.array(yields.columns, dtype=float)


def forward_rates(yields: pd.DataFrame) -> pd.DataFrame:
    """One-year forward rates f^(n) = p^(n-1) - p^(n); f^(1) is the 1-year yield."""
    p = log_prices(yields)
    fwd = pd.DataFrame(index=yields.index)
    fwd["y1"] = yields[1]
    for n in range(2, 11):
        fwd[f"f{n}"] = p[n - 1] - p[n]
    return fwd


def excess_returns(yields: pd.DataFrame, horizon: int = 12) -> pd.DataFrame:
    """Annual log excess returns rx_{t+h}^(n) for n = 2..10, indexed by the origin date t.

    The row dated t holds a return realised at t + h months; it is NaN for the last
    h rows. Downstream code must treat it as known only from date t + h.
    """
    p = log_prices(yields)
    rx = pd.DataFrame(index=yields.index)
    for n in range(2, 11):
        rx[n] = p[n - 1].shift(-horizon) - p[n] - yields[1]
    return rx


def monthly_excess_returns(yields: pd.DataFrame) -> pd.DataFrame:
    """One-month log excess returns of constant-maturity n-year zero bonds, n = 2..10.

    Holding an n-year zero from month m to m+1 earns p_{m+1}^(n-1/12) - p_m^(n). The
    yield at the fractional maturity n-1/12 is interpolated linearly between the
    integer maturities n-1 and n. Financing is at y^(1)/12 (the paper derives the
    risk-free rate from the 1-year yield). The row dated m is the return over m -> m+1.
    """
    p_now = log_prices(yields)
    out = pd.DataFrame(index=yields.index)
    for n in range(2, 11):
        y_frac = (1 / 12) * yields[n - 1] + (11 / 12) * yields[n]
        p_next = -(n - 1 / 12) * y_frac.shift(-1)
        out[n] = p_next - p_now[n] - yields[1] / 12
    return out


# --------------------------------------------------------------------------- #
# Yield readers                                                                #
# --------------------------------------------------------------------------- #
def _month_end_index(idx) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(idx).to_period("M").to_timestamp("M")


def read_gsw(path: Path) -> pd.DataFrame:
    """GSW daily file -> end-of-month yields (decimal, continuously compounded)."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        lines = fh.readlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("Date"))
    df = pd.read_csv(path, skiprows=start, index_col=0, parse_dates=True)
    cols = {f"SVENY{n:02d}": n for n in MATS}
    df = df[list(cols)].rename(columns=cols).apply(pd.to_numeric, errors="coerce")
    df = df.dropna(how="all").sort_index()
    eom = df.groupby(df.index.to_period("M")).last()  # last trading day of each month
    eom.index = eom.index.to_timestamp("M")
    return eom / 100.0  # percent -> decimal; GSW yields are continuously compounded


def read_liu_wu(path: Path) -> pd.DataFrame:
    """Liu-Wu monthly xlsx -> yields at 12, 24, ..., 120 months (decimal, cont. comp.).

    The sheet has one row per month (date as yyyymm or a date) and one column per
    maturity in months (1..360). Yields are annualised, continuously compounded, in
    percent. The header row is located automatically.
    """
    raw = pd.read_excel(path, header=None)
    hdr = None
    for i in range(min(30, len(raw))):
        vals = pd.to_numeric(raw.iloc[i, 1:], errors="coerce")
        if vals.notna().sum() > 100 and {12, 24, 120} <= set(vals.dropna().astype(int)):
            hdr = i
            break
    if hdr is None:
        raise ValueError("Could not find the maturity header row in the Liu-Wu file")
    mats = pd.to_numeric(raw.iloc[hdr, 1:], errors="coerce")
    body = raw.iloc[hdr + 1 :]
    dates = body.iloc[:, 0]
    if np.issubdtype(pd.Series(dates).dtype, np.number) or str(dates.iloc[0]).isdigit():
        idx = pd.to_datetime(dates.astype(int).astype(str), format="%Y%m")
    else:
        idx = pd.to_datetime(dates)
    out = pd.DataFrame(index=_month_end_index(idx))
    for n in MATS:
        col = np.where(mats.values == 12 * n)[0]
        out[n] = pd.to_numeric(body.iloc[:, col[0] + 1], errors="coerce").values
    return out.dropna(how="all") / 100.0


def read_bundesbank(raw_dir: Path, compounding: str = "continuous") -> pd.DataFrame:
    """Bundesbank BBSIS CSVs (1..10 years) -> end-of-month yields (decimal, cont. comp.)."""
    out = {}
    for n in MATS:
        path = raw_dir / f"bbk_zero_{n:02d}y.csv"
        rows = []
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                m = re.match(r"^\s*\"?(\d{4}-\d{2})\"?\s*[,;]\s*\"?([-\d.,]+)\"?", ln)
                if m:
                    rows.append((m.group(1), float(m.group(2).replace(",", "."))))
        s = pd.Series(dict(rows), dtype=float)
        s.index = pd.PeriodIndex(s.index, freq="M").to_timestamp("M")
        out[n] = s
    df = pd.DataFrame(out).sort_index() / 100.0
    if compounding == "annual":
        df = np.log1p(df)  # log(1 + y): fine for -100% < y, i.e. negative yields too
    return df


# --------------------------------------------------------------------------- #
# Macro panels                                                                 #
# --------------------------------------------------------------------------- #
def transform_series(x: pd.Series, tcode: int) -> pd.Series:
    """Apply a McCracken-Ng transformation code (1-7) to make a series stationary."""
    small = 1e-6
    if tcode == 1:
        return x
    if tcode == 2:
        return x.diff()
    if tcode == 3:
        return x.diff().diff()
    if tcode in (4, 5, 6) and (x.dropna() <= small).any():
        LOG.warning("%s has non-positive values; log transform yields NaN there", x.name)
    lx = np.log(x.where(x > small))
    if tcode == 4:
        return lx
    if tcode == 5:
        return lx.diff()
    if tcode == 6:
        return lx.diff().diff()
    if tcode == 7:
        return (x / x.shift(1) - 1.0).diff()
    raise ValueError(f"unknown tcode {tcode}")


def read_fred_md(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read a FRED-MD csv -> (raw levels, tcodes)."""
    df = pd.read_csv(path)
    first = df.columns[0]
    trow = df[df[first].astype(str).str.contains("Transform", case=False, na=False)]
    tcodes = trow.iloc[0, 1:].astype(float).astype(int)
    df = df.drop(trow.index)
    df = df[df[first].notna()]
    df.index = _month_end_index(pd.to_datetime(df[first], format="%m/%d/%Y"))
    df = df.drop(columns=first).apply(pd.to_numeric, errors="coerce")
    return df, tcodes


def balanced_panel(levels: pd.DataFrame, tcodes: pd.Series, start: str, end: str) -> pd.DataFrame:
    """Transform every series and keep those with no missing value in [start, end].

    The transformation uses data before ``start`` (only past values enter a
    difference), so the first sample month is not lost. Series that are missing
    anywhere in the sample are dropped, as in the paper; the list is logged.
    """
    tr = pd.DataFrame({c: transform_series(levels[c], int(tcodes[c])) for c in levels.columns})
    tr = tr.loc[start:end]
    keep = tr.columns[tr.notna().all()]
    dropped = sorted(set(tr.columns) - set(keep))
    LOG.info("macro panel %s..%s: kept %d series, dropped %d %s", start, end, len(keep), len(dropped), dropped)
    return tr[keep]


def read_ea_md_qd_de(dest: Path) -> tuple[pd.DataFrame, pd.Series, dict[str, str]]:
    """Locate and read the German monthly panel inside the EA-MD-QD Zenodo files.

    EA-MD-QD ships spreadsheets (inside a zip) with one sheet/file per country and
    frequency plus transformation codes. File names have changed across releases,
    so the reader searches for a monthly German table that has a transformation-code
    row. Returns (levels, tcodes, descriptions). Raises with a clear message if the
    layout is not recognised, so the mapping can be adapted instead of guessed.
    """
    import zipfile

    for z in dest.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest / "unzipped")
    cands = [p for p in dest.rglob("*") if p.suffix.lower() in {".xlsx", ".xls", ".csv"}]
    LOG.info("EA-MD-QD files: %s", [p.name for p in cands][:40])

    def score(p: Path) -> int:
        n = p.name.lower()
        return 3 * bool(re.search(r"(^|[^a-z])de([^a-z]|$)|germany", n)) + 2 * ("month" in n or re.search(r"_m[._]", n) is not None)

    for path in sorted(cands, key=score, reverse=True):
        if score(path) < 3:
            continue
        sheets = pd.read_excel(path, sheet_name=None, header=None) if path.suffix != ".csv" else {"csv": pd.read_csv(path, header=None)}
        for name, raw in sheets.items():
            first = raw.iloc[:, 0].astype(str).str.lower()
            trow = first[first.str.contains("transf|tcode|code", regex=True)]
            if trow.empty:
                continue
            ti = trow.index[0]
            hdr = raw.iloc[0, 1:].astype(str)
            tcodes = pd.to_numeric(raw.iloc[ti, 1:], errors="coerce")
            body = raw.iloc[ti + 1 :]
            dates = pd.to_datetime(body.iloc[:, 0], errors="coerce")
            ok = dates.notna()
            if ok.sum() < 60:
                continue
            levels = body.loc[ok].iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
            levels.columns = hdr.values
            levels.index = _month_end_index(dates[ok])
            tc = pd.Series(tcodes.values, index=hdr.values).fillna(1).astype(int)
            LOG.info("EA-MD-QD Germany monthly: %s / %s, %d series", path.name, name, levels.shape[1])
            return levels, tc, {c: c for c in levels.columns}
    raise FileNotFoundError(
        "Could not find a German monthly table with transformation codes in data/raw/ea_md_qd. "
        "Inspect the files and adapt read_ea_md_qd_de (log above lists them)."
    )


def _transform_ea(levels: pd.DataFrame, tcodes: pd.Series) -> pd.DataFrame:
    """EA-MD-QD uses its own code list; codes 0/1 = levels, 2 = diff, 3 = 2nd diff, 4 = log,
    5 = dlog, 6 = d2log, 7 = growth-rate diff (same convention as McCracken-Ng)."""
    return pd.DataFrame({c: transform_series(levels[c], max(1, int(tcodes[c]))) for c in levels.columns})


# --------------------------------------------------------------------------- #
# Assembly                                                                     #
# --------------------------------------------------------------------------- #
@dataclass
class Dataset:
    """Everything one experiment needs, aligned on month-end dates."""

    key: str
    yields: pd.DataFrame
    fwd: pd.DataFrame
    rx: pd.DataFrame
    rxm: pd.DataFrame
    macro: pd.DataFrame | None = None
    groups: dict[str, int] = field(default_factory=dict)

    def save(self, out: Path) -> None:
        """Write all panels to ``out`` as parquet/csv."""
        for name in ("yields", "fwd", "rx", "rxm"):
            df = getattr(self, name).copy()
            df.columns = [str(c) for c in df.columns]
            df.to_parquet(out / f"{self.key}_{name}.parquet")
        if self.macro is not None:
            self.macro.to_parquet(out / f"{self.key}_macro.parquet")
            pd.Series(self.groups, name="group").rename_axis("series").to_frame().assign(
                group_name=lambda d: d["group"].map(GROUP_NAMES)
            ).to_csv(out / f"{self.key}_groups.csv")


def load_dataset(key: str, processed: str | Path) -> Dataset:
    """Load a dataset written by :func:`build_all`."""
    out = Path(processed)

    def rd(name: str) -> pd.DataFrame:
        df = pd.read_parquet(out / f"{key}_{name}.parquet")
        if name in ("yields", "rx", "rxm"):
            df.columns = [int(c) for c in df.columns]
        return df

    macro, groups = None, {}
    if (out / f"{key}_macro.parquet").exists():
        macro = pd.read_parquet(out / f"{key}_macro.parquet")
        groups = pd.read_csv(out / f"{key}_groups.csv", index_col=0)["group"].to_dict()
    return Dataset(key, rd("yields"), rd("fwd"), rd("rx"), rd("rxm"), macro, groups)


def make_dataset(key: str, yields: pd.DataFrame, start: str, end: str, macro: pd.DataFrame | None = None,
                 groups: dict[str, int] | None = None, horizon: int = 12) -> Dataset:
    """Cut the sample, compute forwards/targets and align the macro panel."""
    y = yields.loc[start:end].dropna()
    if not y.index.equals(pd.date_range(y.index[0], y.index[-1], freq="ME")):
        raise ValueError(f"{key}: yield sample has gaps")
    ds = Dataset(key, y, forward_rates(y), excess_returns(y, horizon), monthly_excess_returns(y))
    if macro is not None:
        common = y.index.intersection(macro.index)
        ds.yields, ds.fwd = y.loc[common], ds.fwd.loc[common]
        ds.rx, ds.rxm = ds.rx.loc[common], ds.rxm.loc[common]
        ds.macro = macro.loc[common]
        ds.groups = {c: groups[c] for c in macro.columns}
    LOG.info("%s: %s..%s, %d months, %d macro series", key, ds.yields.index[0].date(),
             ds.yields.index[-1].date(), len(ds.yields), 0 if macro is None else macro.shape[1])
    return ds


def _resolve_end(end: str, *indexes: pd.Index) -> str:
    if end != "latest":
        return end
    return str(min(ix.max() for ix in indexes).date())


def build_all(cfg: dict, only: list[str] | None = None) -> dict[str, Dataset]:
    """Build and save every dataset listed in the module docstring."""
    raw, out = Path(cfg["paths"]["raw"]), Path(cfg["paths"]["processed"])
    s = cfg["samples"]
    h = s["horizon"]
    built: dict[str, Dataset] = {}
    want = set(only or ["us_rep", "us_ext", "us_gsw", "de", "de_usmacro"])

    # US yields: Liu-Wu if available, else GSW (logged in DECISIONS)
    gsw = read_gsw(raw / "feds200628.csv") if (raw / "feds200628.csv").exists() else None
    lw_path = raw / cfg["data"]["liu_wu"]["manual_filename"]
    use_lw = cfg["data"]["us_yield_source"] == "liu_wu" and lw_path.exists()
    if cfg["data"]["us_yield_source"] == "liu_wu" and not use_lw:
        LOG.warning("Liu-Wu file missing: the US replication falls back to GSW yields")
    us_y = read_liu_wu(lw_path) if use_lw else gsw
    (out / "us_yield_source.txt").write_text("liu_wu" if use_lw else "gsw")

    fm = cfg["data"]["fred_md"]
    vint = raw / f"fredmd_{fm['replication_vintage']}.csv"
    cur = raw / "fredmd_current.csv"

    def fred_panel(path: Path, start: str, end: str) -> tuple[pd.DataFrame, dict[str, int]]:
        lv, tc = read_fred_md(path)
        # trim the ragged edge: last month where >= 95% of series are reported
        cover = lv.notna().mean(axis=1)
        last_ok = cover[cover >= 0.95].index.max()
        end_ = min(pd.Timestamp(end), last_ok) if end != "latest" else last_ok
        pan = balanced_panel(lv, tc, start, str(end_.date()))
        grp = {c: fred_md_group(c) for c in pan.columns}
        unknown = [c for c, g in grp.items() if g is None]
        if unknown:
            LOG.warning("FRED-MD series without a group label (dropped): %s", unknown)
            pan = pan.drop(columns=unknown)
        return pan, {c: g for c, g in grp.items() if g is not None}

    if "us_rep" in want:
        r = s["us_replication"]
        mac, grp = fred_panel(vint, r["start"], r["end"])
        built["us_rep"] = make_dataset("us_rep", us_y, r["start"], r["end"], mac, grp, h)
    if "us_ext" in want:
        e = s["us_extended"]
        mac, grp = fred_panel(cur, e["start"], "latest")
        end = _resolve_end(e["end"], us_y.index, mac.index)
        built["us_ext"] = make_dataset("us_ext", us_y, e["start"], end, mac, grp, h)
    if "us_gsw" in want and gsw is not None:
        r = s["us_replication"]
        mac, grp = fred_panel(vint, r["start"], r["end"])
        built["us_gsw"] = make_dataset("us_gsw", gsw, r["start"], r["end"], mac, grp, h)

    if {"de", "de_usmacro"} & want:
        de_y = read_bundesbank(raw, cfg["data"]["bundesbank"]["compounding"]).dropna()
        dstart = str(de_y.index[0].date()) if s["de_yields"]["start"] == "earliest" else s["de_yields"]["start"]
        built["de_yields"] = make_dataset("de_yields", de_y, dstart, _resolve_end("latest", de_y.index), None, None, h)
        if "de_usmacro" in want:
            mac, grp = fred_panel(cur, dstart, "latest")
            built["de_usmacro"] = make_dataset("de_usmacro", de_y, dstart, str(mac.index.max().date()), mac, grp, h)
        if "de" in want:
            try:
                lv, tc, desc = read_ea_md_qd_de(raw / "ea_md_qd")
                tr = _transform_ea(lv, tc)
                cover = tr.notna().mean(axis=1)
                ok = cover[cover >= 0.95].index
                tr = tr.loc[ok.min():ok.max()]
                tr = tr.loc[:, tr.notna().all()]
                grp = {c: map_ea_md_qd_group(c, desc.get(c, "")) for c in tr.columns}
                tr = tr[[c for c in tr.columns if grp[c] > 0]]
                grp = {c: grp[c] for c in tr.columns}
                built["de"] = make_dataset("de", de_y, str(tr.index.min().date()), str(tr.index.max().date()), tr, grp, h)
            except FileNotFoundError as exc:
                LOG.error("German macro panel not built: %s", exc)

    for ds in built.values():
        ds.save(out)
    return built


def main() -> None:
    """Command-line entry point: ``python -m src.data.build``."""
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    build_all(load_config(), args.only)


if __name__ == "__main__":
    main()
