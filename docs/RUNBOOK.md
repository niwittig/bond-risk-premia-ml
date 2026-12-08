# Runbook: producing the reported results

Steps for whoever runs the full pipeline (a person or a Claude Code session with network
access to the data hosts listed in the README).

1. `pip install -r requirements.txt`
2. `python -m src.data.download` — check the log. If Liu–Wu fails, download the monthly
   file by hand from the landing page into `data/raw/LW_monthly.xlsx` (otherwise the
   replication falls back to GSW and says so).
3. Read the paper (`papers/`) and fill `config/paper_values.yaml` from Tables 1–2. Check
   every **[verify]** item in `docs/DECISIONS.md`; update `config/config.yaml` where the
   paper differs (architectures, grids) and mark the items as checked.
4. `python -m src.data.build` — check the log: sample dates, number of macro series kept,
   EA-MD-QD file found, German yields start date. Sanity checks: average 10y excess
   return in the US replication sample ≈ 2–3% p.a.; CP in-sample R² on the average
   excess return ≈ 0.3 over 1971–2018 is a plausible range.
5. `python -m pytest -q`
6. `bash run_all.sh --fast` first (writes `results_fast/`), then `bash run_all.sh`.
7. Write `docs/RESULTS_NARRATIVE.md` (appended to `RESULTS_SUMMARY.md` by the report):
   5 key findings, 5 limitations, post-2018 US and Germany paragraphs, suggested figures
   for the manuscript and the 2-minute talk, abstract facts. Every number must come from a
   file in `results/`.
8. Commit `data/raw/` (snapshots + MANIFEST), `results/`, the docs; push.
9. Re-run from a clean clone (`git clone … && bash run_all.sh`) and record the runtime in
   the README.
