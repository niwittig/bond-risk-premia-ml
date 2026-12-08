# Replication decisions and deviations

This file records (1) the specification we implemented, (2) every judgment call or
deviation from Bianchi, Büchner & Tamoni (2021, RFS; "BBT" below), with the reason.
Rule used throughout: where the course brief and the paper disagree on a replication
detail, the paper wins; anything that cannot be replicated is reported as a gap in
Table R3, never silently substituted.

> **Status of the paper check.** The code was written in a workspace that could not reach
> the paper or the data sources. Items marked **[verify]** must be checked against the
> paper PDF (`papers/`, fetched by `python -m src.data.download --only paper`) and its
> Internet Appendix before the final run. When an item is checked, change the tag to
> **[checked: p. X / Table Y]** and update `config/config.yaml` if needed.

## 1. Specification implemented

| Item | Implemented | Where |
|---|---|---|
| Sample | 1971:08–2018:12, monthly, end-of-month yields | `config.samples.us_replication` |
| First forecast | origin 1989:01 (return realised 1990:01) | `oos_first_origin` |
| Yields | Liu–Wu (2021) zero curve, 1–10y, continuously compounded, decimals; GSW as robustness | `src/data/build.py` |
| Target | `rx_{t+12}^(n) = p_{t+12}^(n-1) - p_t^(n) - y_t^(1)`, n = 2..10 | `excess_returns` |
| Predictors (yields) | `y^(1)`, `f^(2)..f^(10)` | `forward_rates` |
| Predictors (macro) | forwards + balanced FRED-MD panel, McCracken–Ng tcodes, vintage 2019-01 | `balanced_panel` |
| Reported maturities | 2, 3, 4, 5, 7, 10 years + equally weighted portfolio of 2–10y | `report.py` |
| Estimation | expanding window; 85/15 chronological train/validation split | `forecast.py` |
| Benchmark | historical mean of rx over the training window (EH) | `HistMean`, `benchmark_forecast` |
| Evaluation | R²_oos vs historical mean; Clark–West; DM; HAC 12 lags | `evaluate.py` |
| Economic value | mean-variance, γ = 5, weights in [−1, 2], EWMA variance α = 0.05, CER gains vs EH | `economic.py` |
| Yields-only NNs | 1 layer (3), 2 layers (5-3), 3 layers (7-5-3) **[verify against BBT Table 1 architectures]** | `config.models.nn.yields_only` |
| Macro NNs | dense macro branch (32 units) + forward branch (3); group ensemble with one hidden layer per FRED-MD group (1 unit each) + forward branch (3) **[verify node counts]** | `config.models.nn.macro` |
| NN training | ReLU, Adam, MSE, batch 32, early stopping (patience 20, ≤500 epochs), L1+L2 penalty and dropout tuned on validation, ≥10 seeds averaged **[verify grids vs Internet Appendix]** | `src/models/nn.py` |
| Tree grids | see `config.models.*_grid` **[verify]** | `src/models/trees.py` |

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
   (elastic-net style). **[verify whether BBT tune L1 and L2 separately]**
7. **Cochrane–Piazzesi.** Implemented as the original two-step: (i) regress the average
   excess return on the forwards to get the CP factor; (ii) regress each maturity on
   the factor. Both steps use the training window only.
8. **PLS / penalised regressions** are fitted per maturity (PLS1), tuned per maturity.
9. **Macro panel.** Series with any missing value in the sample are dropped (balanced
   panel). The exact number kept is logged and reported in `RESULTS_SUMMARY.md`; it can
   differ from BBT's N = 128 depending on the vintage. Series missing from the
   McCracken–Ng group list are dropped (logged). **[verify how BBT treat missing series]**
10. **Macro publication lag.** The main run uses FRED-MD values dated t at origin t, as in
    BBT. Robustness `macro_lag`: everything lagged one month. Real-time vintages
    (revisions) remain a limitation.
11. **CER details.** Weight `w = (μ + σ²/2)/(γσ²)` (log-return Jensen term), clipped to
    [−1, 2]; portfolio return `y^(1) + w·rx` (log approximation); CER = mean − γ/2·var.
    **[verify BBT's exact utility/return definition and annualisation]**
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
    **[verify in the series metadata; switch `data.bundesbank.compounding` if not]**
    Negative yields need no special treatment: no logarithm of a yield is taken
    (`tests/test_identities.py::test_negative_yields_are_fine`).
15. **German macro (EA-MD-QD).** The reader locates the Germany monthly table and its
    transformation codes automatically; series are mapped to the 8 FRED-MD groups by
    keyword (`src/data/groups.py`), unmatched series are dropped, and the mapping is saved
    in `data/processed/de_groups.csv`. The first forecast is made once 96 training
    targets exist; every table reports `n_train_first`. Smaller network and a stronger
    penalty grid (`nn_group_ens_small`). **[verify the file layout on first download]**
16. **German recessions.** CEPR–EABCN euro-area dates (hard-coded in `src/report.py`,
    quarterly peaks/troughs converted to months).
17. **Liu–Wu fallback.** If the Liu–Wu file cannot be downloaded automatically, the US
    replication falls back to GSW yields and `data/processed/us_yield_source.txt` says
    so; this is reported in Table R3 as a source of differences.

## 3. Known gaps vs the paper (to be completed after the run)

Listed in Table R3 next to each number: data vintage, refit frequency, hyperparameter
grids, number of seeds, embargo.
