# Bond Risk Premia with Machine Learning: replication and German Bund extension

AI for Finance capstone (Type B, replication). We replicate **Bianchi, Büchner & Tamoni
(2021), "Bond Risk Premiums with Machine Learning", *Review of Financial Studies* 34(2)**
and apply it to a new context: **German federal government bonds (Bunds)** and the US
sample after the paper (2019–latest, including the 2022 rate shock).

## For the grader: reproduce every table and figure in about 5 minutes

**Colab:** open
[`notebooks/capstone_colab.ipynb`](https://colab.research.google.com/github/niwittig/bond-risk-premia-ml/blob/main/notebooks/capstone_colab.ipynb)
and choose *Runtime → Run all*. **Locally:**

```bash
git clone https://github.com/niwittig/bond-risk-premia-ml.git && cd bond-risk-premia-ml
pip install -r requirements-colab.txt     # or requirements.txt for the exact pinned versions
bash run_all.sh
```

What this does: the raw data snapshot (`data/raw/`, hashed in `MANIFEST.csv`) and every
model's out-of-sample forecasts (`results/forecasts/`) are committed. The run rebuilds the
panels from the raw files, runs the 35 tests, finds every forecast already saved, and
recomputes all statistics, tables and figures from them into `results/` (identical to the
committed ones). Nothing is downloaded and no model is re-estimated. Tested 2026-12-08 from a
fresh clone on Python 3.12 with pandas 2.2, scikit-learn 1.6 and torch 2.6: about 1 minute
after installation, all 31 result tables identical to the committed files.

To re-estimate every model from scratch (about 4 hours on 4 CPU cores):
`python -m src.pipeline --force && python -m src.report`. Linear models and trees
reproduce exactly (fixed seeds); neural-network forecasts can differ in the last decimals
across machines and library versions. `bash run_all.sh --fast` is a 10-minute
re-estimation with fewer seeds and refits (writes to `results_fast/`, not the reported numbers).

Where the manuscript's numbers come from: `results/RESULTS_SUMMARY.md` (section 6 maps
every table and figure to its file); narrative in `docs/RESULTS_NARRATIVE.md`.

**Question.** Can machine learning forecast 1-year excess returns on 2–10-year government
bonds better than the expectations hypothesis (constant risk premium) and classical linear
predictors (Cochrane–Piazzesi, principal components), and is the improvement
economically valuable for an investor?

**Success metrics.** Out-of-sample R² vs the historical mean with Clark–West tests;
Diebold–Mariano comparisons; certainty-equivalent return gains (γ = 5); a timing strategy's
Sharpe ratio, maximum drawdown, turnover and returns net of transaction costs.

Results: [`results/RESULTS_SUMMARY.md`](results/RESULTS_SUMMARY.md). Design choices:
[`docs/DECISIONS.md`](docs/DECISIONS.md). Q&A preparation:
[`docs/DEFENSE_NOTES.md`](docs/DEFENSE_NOTES.md). AI disclosure:
[`docs/AI_USAGE.md`](docs/AI_USAGE.md).

## How to run

**Google Colab (recommended).** Open
[`notebooks/capstone_colab.ipynb`](https://colab.research.google.com/github/niwittig/bond-risk-premia-ml/blob/main/notebooks/capstone_colab.ipynb)
and choose *Runtime → Run all*. It clones this repository, installs the requirements
(`requirements-colab.txt`), rebuilds every table and figure from the committed forecasts
(about 5 minutes) and displays them. Set `REESTIMATE = True` in the first cell to
re-estimate all models instead (about 4 hours).

**Locally** (Python ≥ 3.11):

```bash
git clone https://github.com/niwittig/bond-risk-premia-ml.git
cd bond-risk-premia-ml
pip install -r requirements.txt
bash run_all.sh          # full specification (as reported)
bash run_all.sh --fast   # quick check: fewer seeds/refits, writes to results_fast/
```

`run_all.sh` = download → build panels → tests → forecasts → evaluation/report. Forecasts
are cached in `results/forecasts/`, so re-running only re-does what is missing
(`python -m src.pipeline --force` re-estimates everything).

| Mode | What changes | Runtime (4-core CPU) |
|---|---|---|
| `--fast` | 3 seeds, refits every 12–24 months, small grids | 9 min on the real data (measured 2026-12-08, 4 cores) |
| full | 10 seeds, linear models refit monthly, trees/NNs every 12 months, full grids | about 4 h on 4 cores (stage times in `results/runtime_log.json`) |

## Data sources

All files are downloaded by `src/data/download.py` into `data/raw/`; each is listed in
`data/raw/MANIFEST.csv` with its URL, download time and SHA-256 hash. If a download fails
the script stops with manual instructions; it never fabricates data.

| Data | Source | Use | Licence / terms |
|---|---|---|---|
| US zero-coupon yields | Liu & Wu (2021, JFE), Cynthia Wu's data page | replication (paper's source) | free for research, cite Liu & Wu (2021) |
| US zero-coupon yields | Gürkaynak, Sack & Wright (2007), Federal Reserve `feds200628.csv` | robustness | public domain (Federal Reserve) |
| US macro | FRED-MD (McCracken & Ng 2016), vintage 2019-01 and current | predictors | free, cite McCracken & Ng |
| German yields | Deutsche Bundesbank, term structure of listed Federal securities (BBSIS, Svensson), 1–10y | extension | Bundesbank terms of use (free, cite source) |
| Euro-area / German macro | EA-MD-QD (Barigozzi & Lissona), Zenodo, latest record (DOI in `data/raw/ea_md_qd/zenodo_record.json`) | extension | CC-BY 4.0 (Zenodo) |
| US recessions | NBER indicator `USREC` via FRED | error analysis | free |
| Euro-area recessions | CEPR–EABCN dating committee (hard-coded dates) | error analysis | public |

## Repository map

```
config/config.yaml        all settings: samples, grids, seeds, refit_every, fast_mode, costs
config/paper_values.yaml  the paper's reported R² (Table R3 only)
src/data/download.py      downloads + MANIFEST
src/data/build.py         yields → forwards, excess returns; macro transformations; groups
src/models/               linear.py (EH, CP, PCR, PLS, ridge/lasso/enet), trees.py, nn.py
src/forecast.py           expanding-window engine with embargo and caching
src/evaluate.py           R²_oos, Clark–West, Diebold–Mariano (HAC), CSSED
src/economic.py           CER, staggered strategy, Sharpe, drawdown, turnover, costs
src/interpret.py          permutation importance by macro group, SHAP
src/pipeline.py           experiments A–G (estimation)
src/report.py             all tables/figures + results/RESULTS_SUMMARY.md
tests/                    leakage, identities, model shapes; synthetic data for tests only
notebooks/                Colab notebook
results/                  tables/ figures/ forecasts/ robustness/
docs/                     DECISIONS, DEFENSE_NOTES, AI_USAGE
```

## Reproducibility

Global seed in `config.yaml`; deterministic torch kernels requested; pinned package
versions in `requirements.txt`; raw data snapshots and hashes in `data/raw/`; every table
and figure file is listed with a caption in `results/RESULTS_SUMMARY.md`.

## Licence

Code: MIT (see `LICENSE`). Data remain under their providers' terms (table above).
