"""Download every raw data file used by the project into ``data/raw/``.

Each file is recorded in ``data/raw/MANIFEST.csv`` with its source URL, the UTC
download time and a SHA-256 hash. Files already present are kept (and only
re-hashed) unless ``--force`` is given, so a committed snapshot is reused and the
published results stay reproducible after later data revisions.

If a source cannot be reached the script stops with manual-download
instructions. It never fabricates or simulates data.

Usage::

    python -m src.data.download            # everything
    python -m src.data.download --only bundesbank fred_md
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests

from src.utils import load_config, setup_logging

LOG = logging.getLogger("brp.download")
# The default python-requests User-Agent is used on purpose: the St. Louis Fed CDN
# drops connections from browser-like or custom agent strings.
HEADERS: dict[str, str] = {}
TIMEOUT = 120


class DownloadError(RuntimeError):
    """Raised when a source cannot be downloaded automatically."""


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get(url: str, **kw) -> requests.Response:
    """HTTP GET with a browser-like header; raises ``DownloadError`` on failure."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, **kw)
        r.raise_for_status()
        return r
    except requests.RequestException as exc:
        raise DownloadError(f"GET {url} failed: {exc}") from exc


def _save(content: bytes, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    LOG.info("saved %s (%d bytes)", dest.name, len(content))
    return dest


def update_manifest(raw_dir: Path, filename: str, url: str, note: str = "") -> None:
    """Add or replace the manifest row for ``filename``."""
    manifest = raw_dir / "MANIFEST.csv"
    rows: list[dict[str, str]] = []
    if manifest.exists():
        with open(manifest, newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r["file"] != filename]
    path = raw_dir / filename
    rows.append(
        {
            "file": filename,
            "source_url": url,
            "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sha256": sha256(path),
            "bytes": str(path.stat().st_size),
            "note": note,
        }
    )
    rows.sort(key=lambda r: r["file"])
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _exists(raw: Path, name: str, force: bool) -> bool:
    if (raw / name).exists() and not force:
        LOG.info("%s already present: keeping the committed snapshot", name)
        return True
    return False


# --------------------------------------------------------------------------- #
# Sources                                                                      #
# --------------------------------------------------------------------------- #
def download_gsw(cfg: dict, raw: Path, force: bool) -> None:
    """Gurkaynak-Sack-Wright (2007) daily zero-coupon curve from the Federal Reserve."""
    name, url = "feds200628.csv", cfg["data"]["gsw"]["url"]
    if _exists(raw, name, force):
        return
    _save(_get(url).content, raw / name)
    update_manifest(raw, name, url, "GSW daily Svensson zero yields, percent, cont. comp.")


def download_liu_wu(cfg: dict, raw: Path, force: bool) -> None:
    """Liu & Wu (2021) monthly zero-coupon yields (paper's source).

    The file lives on Google Drive behind Cynthia Wu's data page. We scrape the
    page for Drive links whose anchor text mentions monthly yields. If that fails
    the user is told exactly which file to save by hand.
    """
    lw = cfg["data"]["liu_wu"]
    name = lw["manual_filename"]
    if _exists(raw, name, force):
        return
    page = lw["landing_page"]
    try:
        html = _get(page).text
        ids = []
        html = html.replace("&amp;", "&")
        for m in re.finditer(r'href="([^"]*(?:drive|docs)\.google\.com[^"]*)"[^>]*>(.*?)</a>', html, re.S | re.I):
            href, text = m.group(1), re.sub("<[^>]+>", "", m.group(2))
            fid = re.search(r"(?:/d/|id=)([A-Za-z0-9_-]{20,})", href)
            if fid:
                ids.append((fid.group(1), text.strip()))
        LOG.info("Liu-Wu page lists %d Drive links: %s", len(ids), [t for _, t in ids][:10])
        monthly = [i for i, t in ids if re.search(r"month", t, re.I)] or [i for i, _ in ids]
        monthly = list(dict.fromkeys(monthly))
        for fid in monthly:
            url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
            r = _get(url)
            if r.content[:2] == b"PK":  # xlsx = zip container
                _save(r.content, raw / name)
                update_manifest(raw, name, url, "Liu-Wu monthly zero yields (xlsx)")
                return
        raise DownloadError("no Drive link returned an xlsx file")
    except DownloadError as exc:
        raise DownloadError(
            f"{exc}\nMANUAL STEP: open {page}, download the MONTHLY zero-coupon yield "
            f"spreadsheet and save it as data/raw/{name}; then rerun. Or set "
            f"data.us_yield_source: gsw in config/config.yaml to use the Fed's GSW curve."
        ) from exc


def download_fred_md(cfg: dict, raw: Path, force: bool) -> None:
    """FRED-MD: the replication vintage (2019-01) and the latest monthly vintage.

    Since 2025 the files live under www.stlouisfed.org/-/media/...; the old
    files.stlouisfed.org URLs redirect to the FRED home page (HTML, status 200), so
    every download is checked to start with the ``sasdate`` header. The latest vintage
    is the first ``monthly/YYYY-MM-md.csv`` link on the landing page; historical
    vintages come from the "historical vintages" zip.
    """
    fm = cfg["data"]["fred_md"]
    vintage = fm["replication_vintage"]
    base = "https://www.stlouisfed.org"
    html = _get(fm["landing_page"]).text.replace("&amp;", "&")

    def is_fred_md(content: bytes) -> bool:
        return content.lstrip(b"\xef\xbb\xbf")[:7].lower() == b"sasdate"

    # latest vintage
    name = "fredmd_current.csv"
    if not _exists(raw, name, force):
        links = re.findall(r'href="([^"]*/monthly/(\d{4}-(?:rev-)?\d{2})-md\.csv[^"]*)"', html, re.I)
        if not links:
            raise DownloadError(f"MANUAL STEP: download the latest FRED-MD csv from {fm['landing_page']} as data/raw/{name}")
        url = links[0][0] if links[0][0].startswith("http") else base + links[0][0]
        r = _get(url)
        if not is_fred_md(r.content):
            raise DownloadError(f"{url} did not return a FRED-MD csv")
        _save(r.content, raw / name)
        update_manifest(raw, name, url, f"FRED-MD monthly panel, vintage {links[0][1]}")

    # replication vintage
    name = f"fredmd_{vintage}.csv"
    if _exists(raw, name, force):
        return
    zips = [z for z in re.findall(r'href="([^"]+\.zip[^"]*)"', html, re.I) if "vintages-of-fred-md" in z.lower() or "historical_fred-md" in z.lower()]
    for z in zips:
        zurl = z if z.startswith("http") else base + z
        zf = zipfile.ZipFile(io.BytesIO(_get(zurl).content))
        hit = [n for n in zf.namelist() if n.endswith(f"{vintage}.csv") and not n.startswith("__MACOSX")]
        if hit and is_fred_md(zf.read(hit[0])):
            _save(zf.read(hit[0]), raw / name)
            update_manifest(raw, name, zurl + "#" + hit[0], f"FRED-MD vintage {vintage} from the historical-vintages zip")
            return
    raise DownloadError(
        f"MANUAL STEP: download FRED-MD vintage {vintage} from {fm['landing_page']} "
        f"(Historical vintages zip) and save it as data/raw/{name}."
    )


def download_bundesbank(cfg: dict, raw: Path, force: bool) -> None:
    """Bundesbank Svensson zero-coupon yields on listed Federal securities, 1-10 years."""
    bb = cfg["data"]["bundesbank"]
    for n in range(1, 11):
        name = f"bbk_zero_{n:02d}y.csv"
        if _exists(raw, name, force):
            continue
        url = bb["url_template"].format(nn=f"{n:02d}")
        _save(_get(url).content, raw / name)
        update_manifest(raw, name, url, f"Bundesbank BBSIS {n}y zero yield, monthly, % p.a.")


def download_ea_md_qd(cfg: dict, raw: Path, force: bool) -> None:
    """EA-MD-QD (Barigozzi & Lissona) latest Zenodo record: all files + record metadata."""
    dest = raw / "ea_md_qd"
    if dest.exists() and any(dest.iterdir()) and not force:
        LOG.info("ea_md_qd already present: keeping the committed snapshot")
        return
    hits = _get(cfg["data"]["ea_md_qd"]["zenodo_search"]).json()["hits"]["hits"]
    hits = [h for h in hits if "EA-MD-QD" in h["metadata"]["title"]]
    if not hits:
        raise DownloadError("MANUAL STEP: find EA-MD-QD on zenodo.org and save its files in data/raw/ea_md_qd/")
    rec = hits[0]
    dest.mkdir(parents=True, exist_ok=True)
    meta = {k: rec.get(k) for k in ("id", "doi", "created", "updated", "links")}
    meta["title"] = rec["metadata"]["title"]
    meta["version"] = rec["metadata"].get("version")
    (dest / "zenodo_record.json").write_text(json.dumps(meta, indent=2))
    update_manifest(raw, "ea_md_qd/zenodo_record.json", rec["links"]["self"], f"DOI {rec.get('doi')}")
    for f in rec["files"]:
        url = f["links"]["self"]
        _save(_get(url).content, dest / f["key"])
        update_manifest(raw, f"ea_md_qd/{f['key']}", url, f"EA-MD-QD {meta['version']} DOI {rec.get('doi')}")


def download_recessions(cfg: dict, raw: Path, force: bool) -> None:
    """NBER-based US recession indicator (FRED USREC)."""
    name, url = "USREC.csv", cfg["data"]["recessions"]["us_url"]
    if _exists(raw, name, force):
        return
    _save(_get(url).content, raw / name)
    update_manifest(raw, name, url, "NBER recession indicator via FRED")


def download_paper(cfg: dict, raw: Path, force: bool) -> None:
    """Open-access PDF of the paper (WRAP); saved to ``papers/`` (not committed)."""
    papers = Path(cfg["paths"]["papers"])
    name = "Bianchi_Buechner_Tamoni_2021_RFS.pdf"
    if (papers / name).exists() and not force:
        return
    page = cfg["data"]["paper"]["landing_page"]
    html = _get(page).text
    pdfs = re.findall(r'href="([^"]+\.pdf)"', html, re.I)
    if not pdfs:
        raise DownloadError(f"MANUAL STEP: download the PDF from {page} into papers/{name}")
    url = pdfs[0] if pdfs[0].startswith("http") else "https://wrap.warwick.ac.uk" + pdfs[0]
    _save(_get(url).content, papers / name)


SOURCES: dict[str, Callable[[dict, Path, bool], None]] = {
    "liu_wu": download_liu_wu,
    "gsw": download_gsw,
    "fred_md": download_fred_md,
    "bundesbank": download_bundesbank,
    "ea_md_qd": download_ea_md_qd,
    "recessions": download_recessions,
    "paper": download_paper,
}
OPTIONAL = {"paper", "liu_wu"}  # failures here do not stop the pipeline


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", choices=list(SOURCES), help="subset of sources")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args(argv)
    cfg = load_config()
    raw = Path(cfg["paths"]["raw"])
    failures = []
    for key in args.only or SOURCES:
        try:
            SOURCES[key](cfg, raw, args.force)
        except DownloadError as exc:
            level = logging.WARNING if key in OPTIONAL else logging.ERROR
            LOG.log(level, "[%s] %s", key, exc)
            if key not in OPTIONAL:
                failures.append(key)
    if failures:
        LOG.error("Required sources failed: %s. Follow the MANUAL STEP messages above.", failures)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
