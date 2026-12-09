# Replication decisions and deviations

This file records (1) the specification we implemented, (2) every judgment call or
deviation from Bianchi, Büchner & Tamoni (2021, RFS; "BBT" below), with the reason.
Rule used throughout: where the course brief and the paper disagree on a replication
detail, the paper wins; anything that cannot be replicated is reported as a gap in
Table R3, never silently substituted.

> **Status of the paper check (2026-12-08).** Every former **[verify]** item was checked
> against the WRAP accepted manuscript (https://wrap.warwick.ac.uk/151797, which includes
> the appendices). Page numbers below refer to that PDF. Tags now read
> **[checked: ...]**; where the paper differs from what we can run, the difference is
> stated and listed in Section 3.

## 1. Specification implemented

| Item | Implemented | Where |
|---|---|---|
| Sample | 1971:08–2018:12, monthly, end-of-month yields **[checked: p. 16]**. The FRED-MD 2019-01 vintage is ragged in 2018:12, so the last *origin* row is 2018:11; the last realised return used is still 2018:12 (origin 2017:12), so the evaluation window is unchanged | `config.samples.us_replication` |
| First forecast | origin 1989:01 (return realised 1990:01) **[checked: p. 17, "forecast made on January 1989"]** | `oos_first_origin` |
| Yields | Liu–Wu (2021) zero curve, 1–10y, continuously compounded, decimals; GSW as robustness | `src/data/build.py` |
| Target | `rx_{t+12}^(n) = p_{t+12}^(n-1) - p_t^(n) - y_t^(1)`, n = 2..10 | `excess_returns` |
| Predictors (yields) | `y^(1)`, `f^(2)..f^(10)` | `forward_rates` |
| Predictors (macro) | forwards + balanced FRED-MD panel, McCracken–Ng tcodes, vintage 2019-01 | `balanced_panel` |
| Reported maturities | 2, 3, 4, 5, 7, 10 years + equally weighted portfolio of those six maturities (1/6 Σ, **[checked: p. 17]**) | `samples.ew_maturities`, `report.py` |
| Estimation | expanding window; 85/15 chronological train/validation split | `forecast.py` |
| Benchmark | historical mean of rx over the training window (EH) | `HistMean`, `benchmark_forecast` |
| Evaluation | R²_oos vs historical mean; Clark–West; DM; HAC 12 lags | `evaluate.py` |
| Economic value | mean-variance, γ = 5, weights in [−1, 2], EWMA variance α = 0.05, CER gains vs EH | `economic.py` |
| Yields-only NNs | 1 layer (3), 2 layers (3-3), 3 layers (3-3-3) **[checked: Table 1 rows "NN - 1 Layer (3 nodes)", "2 Layer (3 nodes each)", "3 Layer (3 nodes each)"]**. Table 1 also reports 5- and 7-node variants, not run here | `config.models.nn.yields_only` |
| Macro NNs | dense macro branch (32 units) + forward-rate net (3); group ensemble with one hidden layer per FRED-MD group (1 unit each) + forward-rate net (3) **[checked: Table 2 rows "NN 1 Layer (32 nodes), fwd rates net (1 layer: 3 nodes)" and "NN 1 Layer Group Ensem (1 node per group), fwd rates net (1 layer: 3 nodes)"; Fig. 3]** | `config.models.nn.macro` |
| NN training | ReLU, Adam, MSE, batch 32, early stopping (patience 20, ≤500 epochs), L1+L2 penalty ∈ {1e-4, 1e-3, 1e-2} and dropout ∈ {0.1, 0.3, 0.5} tuned on validation, 10 seeds averaged. **[checked: App. E.4 and Table F.1]** BBT use SGD with Nesterov momentum, He-normal initialisation, batch normalisation after the last ReLU layer, ≤1000 epochs, patience 20, and re-tune hyperparameters every 5 years (group ensemble grid: dropout 0.1/0.3/0.5, penalty 0.01/0.001 on the group nets and 1e-4 on the forward net). Our optimiser (Adam), the missing batch normalisation and the 500-epoch cap are deviations (Section 3) | `src/models/nn.py` |
| Tree grids | see `config.models.*_grid` **[checked: App. E.3 names the tuned hyperparameters (number of trees, depth, share of predictors, learning rate) but gives no grid values; ours are our own choice]** | `src/models/trees.py` |

## 2. Judgment calls and deviations

1. **Training cut-off and the embargo.** At origin T we train on predictor dates ≤ T−12
   (the return of row T−12 is realised exactly at T, the same month-end the forecast is
   made). Within the window, 12 rows are dropped between the train and validation
   blocks (embargo) so overlapping 12-month targets cannot leak from validation into
   training. The paper does not describe an embargo; it costs ~12 observations per
   re-estimation and only makes the exercise more conservative. Tested in
   `tests/test_no_leakage.py`.
2. **Standardisation.** Predictors are standardised with the mean/std of the whole usable
   window at each re-estimation (train + validation, never later data). Targets are
   standardised per maturity inside each model (training moments) so penalty grids are
   scale free; forecasts are transformed back.
3. **Refit on train + validation.** Linear models and trees choose hyperparameters on the
   validation block, then are re-estimated on the full window with those values
   (`refit_on_full_window: true`). Neural nets keep the early-stopped weights (they need
   the validation block for early stopping), as in BBT.
4. **Refit frequency.** BBT re-estimate every month. We refit linear models monthly and
   trees/NNs every 12 months (`refit_every`); between refits the latest fitted model is
   applied to new predictors (no look-ahead). Robustness table `refit_frequency`
   compares monthly vs annual refits for ridge.
5. **Seed averaging is done jointly.** All (penalty × dropout) configurations × 10 seeds
   for a given learning rate are trained as one batched ensemble with independent
   weights, mini-batch orders and early-stopping states. The configuration with the
   lowest validation MSE *of its seed-averaged forecast* is selected and its 10 members
   are averaged. Mathematically identical to training them one by one; ~50× faster.
6. **One penalty parameter for L1 and L2.** The grid value λ multiplies `‖w‖₁ + ‖w‖²₂`
   (elastic-net style). **[checked: Table F.1 lists a single "L1/L2 penal" value per sub-net, so one
   parameter is consistent with the paper; BBT allow a different value on the forward-rate net,
   we use one value for the whole network]**
7. **Cochrane–Piazzesi.** Implemented as the original two-step: (i) regress the average
   excess return on the forwards to get the CP factor; (ii) regress each maturity on
   the factor. Both steps use the training window only.
8. **PLS / penalised regressions** are fitted per maturity (PLS1), tuned per maturity.
9. **Macro panel.** Series with any missing value in the sample are dropped (balanced
   panel). The exact number kept is logged and reported in `RESULTS_SUMMARY.md`; it can
   differ from BBT's N = 128 depending on the vintage. Series missing from the
   McCracken–Ng group list are dropped (logged). **[checked: p. 11 and footnote 8: BBT use a
   balanced panel of N = 128 and leave 4 series unclassified; they do not name a vintage.]** With
   the 2019-01 vintage the balanced 1971:08–2018:11 panel has 120 series (7 dropped for gaps:
   ACOGNO, BUSINVx, CMRMTSPLx, ISRATIOx, S&P PE ratio, TWEXMMTH, UMCSENTx). Single-month
   interior gaps are filled with the previous month's value before transforming (no
   look-ahead); this matters only for the current vintage, where October 2025 (US government
   shutdown: no CPI or household survey) and April 2020 (CP3Mx) are missing. The extended US
   panel keeps 123 series.
10. **Macro publication lag.** The main run uses FRED-MD values dated t at origin t, as in
    BBT. Robustness `macro_lag`: everything lagged one month. Real-time vintages
    (revisions) remain a limitation.
11. **CER details.** **[checked: Section 6.1, pp. 29-30]** Weight `w = μ/(γσ²)` (BBT's
    mean-variance solution, no Jensen term), clipped to [−1, 2], γ = 5; σ² is the EWMA
    (α = 0.05) of the model's own past squared forecast errors (Thornton & Valente 2012, as in
    BBT), with the EWMA variance of realised excess returns before 12 errors are available;
    portfolio return `y^(1) + w·rx`; CER = mean − γ/2·var (Fleming et al. 2001), in % per year
    (returns are annual holding-period returns, so no further annualisation). The test is a
    HAC t-test on utility differences, as BBT's Diebold–Mariano regression.
12. **Practitioner strategy (not in BBT).** 12 staggered tranches, monthly excess returns
    of constant-maturity bonds `n·y_m^(n) − (n−1/12)·y_{m+1}^(n−1/12) − y_m^(1)/12`, with
    the fractional-maturity yield interpolated linearly. Financing at the 1-year yield/12
    (BBT derive the risk-free rate from the 1-year yield; there is no 1-month rate on the
    Bundesbank curve). Transaction costs per unit of notional traded.
13. **Forward rates are near unit-root.** We keep them in levels as BBT do; tree models
    cannot extrapolate beyond the training range of the targets/predictors, which matters
    for the 2022 rate shock and for negative German yields (2015–2021).
14. **German yields.** Bundesbank Svensson spot rates are treated as continuously
    compounded (the Svensson functional form defines continuously compounded spot rates).
    **[checked: the BBSIS CSV metadata gives only "percent"; the Svensson (1994) spot-rate
    function the Bundesbank uses is a continuously compounded zero rate, so `continuous` is kept]**
    Negative yields need no special treatment: no logarithm of a yield is taken
    (`tests/test_identities.py::test_negative_yields_are_fine`).
15. **German macro (EA-MD-QD).** The reader locates the Germany monthly table and its
    transformation codes automatically; series are mapped to the 8 FRED-MD groups by
    keyword (`src/data/groups.py`), unmatched series are dropped, and the mapping is saved
    in `data/processed/de_groups.csv`. The first forecast is made once 96 training
    targets exist; every table reports `n_train_first`. Smaller network and a stronger
    penalty grid (`nn_group_ens_small`). **[checked on the 2026-11 release (Zenodo DOI
    10.5281/zenodo.24689728): `DEdata.xlsx` with sheets `data` (2000:01–2026:11) and `info`
    (Frequency, Class, TR1–TR3).]** We keep the 40 monthly series and use the release's "light"
    transformation codes (TR2), converted from EA-MD-QD codes (1 log, 2 Δlog, 3 Δ²log, 4 level,
    5 Δ, 6 Δ²) to McCracken–Ng codes. Groups come from an explicit mnemonic map
    (`groups._EA_PREFIX`): output (IP), labour (unemployment), housing (construction
    confidence), orders/sales and surveys, interest and exchange rates (10y rate, REER), prices
    (PPI, HICP), stock market (share prices); there is no monthly money/credit series. The
    balanced panel runs 2000:02–2026:09.
16. **German recessions.** CEPR–EABCN euro-area dates (hard-coded in `src/report.py`,
    quarterly peaks/troughs converted to months).
17. **Liu–Wu fallback.** If the Liu–Wu file cannot be downloaded automatically, the US
    replication falls back to GSW yields and `data/processed/us_yield_source.txt` says
    so; this is reported in Table R3 as a source of differences.

## 3. Known gaps vs the paper

Sources of difference between our numbers and BBT's Tables 1–2 (Table R3):

1. **Yield data vintage.** Liu–Wu's current release (1961:06–2025:12, downloaded 2026-12-08)
   is a later vintage than the 2019 file BBT used; the curve is re-estimated with each release.
2. **Macro data.** FRED-MD 2019-01 vintage, 120 balanced series vs BBT's 128.
3. **Refit frequency.** Linear models monthly; trees and NNs every 12 months (BBT: every
   month, NN hyperparameters every 5 years).
4. **NN training.** Adam instead of SGD with Nesterov momentum; no batch normalisation;
   ≤500 epochs (BBT ≤1000); 10 seeds averaged; one penalty for the whole network.
5. **Tree grids** are our own (BBT give none).
6. **Embargo** of 12 months between training and validation (BBT: none described).
7. **PLS and CP** have no directly comparable row in BBT Table 1 (PLS uses fixed 3 or 5
   components there; there is no CP row) and are left blank in Table R3.

## 4. Implementation notes from the real-data run (2026-12-08)

- Lasso and elastic net tune the penalty along one warm-started coordinate-descent path
  (`sklearn.linear_model.enet_path`) per l1-ratio; this solves the same problems as fitting
  each alpha separately (checked: identical choices and forecasts) and is about 4x faster.
- Stage H (`src.pipeline`, table `robustness/lookahead_diagnostic`) re-runs six models with
  an overlapping-target look-ahead on purpose, to measure how much such a leak inflates
  R²_oos. It is a diagnostic only; no other table uses it.
- Stage I (`robustness/nn_bbt_training`) re-estimates the two main networks with BBT's own
  training settings (config `models.nn_bbt_training`): SGD with Nesterov momentum (0.9,
  learning rate 0.01, not reported by BBT), batch normalisation after the last ReLU layer,
  up to 1000 epochs, weights re-estimated every month, hyperparameters re-tuned every 60
  months. One penalty for the whole network (BBT use 1e-4 on the forward-rate net).
- Outlier: after the McCracken–Ng transformation (tcode 7), NONBORRES has one observation
  (2008-02) several hundred pre-1989 standard deviations from its mean. We keep it (BBT's
  balanced panel contains it too), but it makes permutation importance of the group-ensemble
  NN uninformative; the importance figure therefore uses the random forest (permutation and
  SHAP). Winsorising the macro panel is a natural extension we did not run.
  The same outlier drives the group-ensemble NN's 10-year loss: its forecasts at the
  2008-02 and 2008-03 origins account for 99.7% of its excess squared error over the
  historical mean (computed from `results/forecasts/us_nn_group_ens_macro.parquet`).
