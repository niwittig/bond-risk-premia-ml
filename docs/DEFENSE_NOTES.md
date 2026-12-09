# Defense notes: plain-language explanations for the Q&A

Each block: what it is, why it was done, the likely professor question and a short
answer. Numbers refer to files in `results/` (see `results/RESULTS_SUMMARY.md`).

---

## Data

**What.** US zero-coupon yields (Liu–Wu 2021, the paper's source; GSW from the Fed as a
check), 1–10 year maturities, end of month, 1971:08 onwards. US macro: FRED-MD, the
standard 128-series monthly panel, using the January 2019 vintage for the replication.
Germany: Bundesbank zero-coupon curve for Federal securities (Svensson method) and the
EA-MD-QD euro-area macro database (Germany block).
**Why.** Same sources as the paper, so differences come from method, not data. Old FRED-MD
vintage = the data the authors could have had.
**Q: Why not use the latest FRED-MD for the replication?** Macro data get revised. The
2019 vintage is closest to what BBT used; the latest vintage is used for the extension.
**Q: How did you handle missing values?** Macro series with any gap in the sample are
dropped (balanced panel, as in the paper); the list of dropped series is logged. Yields
have no gaps (checked in code).

## Target and forward rates

**What.** `rx_{t+12}^(n) = p_{t+12}^(n−1) − p_t^(n) − y_t^(1)`: buy an n-year zero bond,
sell it a year later as an (n−1)-year bond, minus the 1-year risk-free yield. Log price
`p = −n·y`. Forward rate `f^(n) = p^(n−1) − p^(n)`.
**Why.** Standard definition (Cochrane–Piazzesi 2005, BBT). Forward rates summarise the
whole curve and are what CP showed predicts bond returns.
**Q: Are yields continuously compounded?** Yes, all converted to continuously compounded
decimals; identities are unit-tested (`tests/test_identities.py`).
**Q: What about negative German yields?** No logarithm of a yield is ever taken, so they
are fine (tested).

## Leakage, embargo and validation

**What.** The target is a 12-month return, so consecutive monthly observations overlap
by 11 months. At forecast date T, a return that starts at s is only known at s+12, so
training may only use rows with s ≤ T−12. Inside the training window the last 15% is the
validation set, with a 12-month gap (embargo) between train and validation.
**Why.** A naive split that uses rows up to T leaks future returns and inflates R².
**Q: How do you know there is no leakage?** `tests/test_no_leakage.py` checks that every
training target is realised by the forecast date, that the embargo separates the blocks,
and that changing returns realised after T leaves the forecast at T unchanged.
**Q: Scalers/PCA?** Predictors are standardised with the mean and standard deviation of the
whole usable window at each re-estimation (train + validation, never later data); PCA and
the other estimators are then fitted on that window. Nothing from the test period enters.

## Models

**Historical mean (EH).** Expectations hypothesis = constant risk premium; forecast is the
training mean. It is the benchmark of R²_oos and CER.
**Cochrane–Piazzesi.** One factor: a linear combination of forward rates (tent-shaped),
estimated by OLS on the average excess return; each maturity loads on it. Classical
benchmark the ML models must beat.
**PCR (3/5/10 PCs).** Regress on principal components of the forwards; 3 PCs = level,
slope, curvature.
**PLS.** Like PCR but components chosen to covary with the target; number tuned (1–5).
**Ridge / Lasso / Elastic net.** Linear regression with a penalty that shrinks (ridge) or
selects (lasso) coefficients; penalty tuned on validation. Key "simpler" competitor:
if they match the NN, the nonlinearity is not needed.
**Trees (boosting, random forest, extra trees).** Nonlinear, capture interactions; cannot
extrapolate outside the training range (relevant for 2022 and negative yields).
**Neural networks.** Small feed-forward nets (ReLU), Adam, early stopping, L1/L2 and
dropout tuned on validation. Small because the sample is small (~200–550 monthly
observations, heavily overlapping).
**Q: Why ML at all if R² is small?** In finance a few percent of R² is economically large;
the economic tests (CER, Sharpe) check whether it matters for an investor.

## Group-ensemble network

**What.** One small sub-network per economic group of macro series (output, labour,
housing, consumption/orders, money/credit, rates/FX, prices, stock market) plus one for
the forward rates; their outputs are combined linearly to forecast all maturities.
**Why.** It is BBT's best macro model: it forces the network to summarise each economic
category separately, which reduces parameters and gives interpretable group effects.
**Q: Difference to a dense network?** A dense layer mixes all 128 series from the start
(many parameters, overfits); the group ensemble has block-diagonal weights (tested in
`tests/test_models_shapes.py`).

## Seed averaging

**What.** Each network is trained from 10 random initialisations and the forecasts are
averaged.
**Why.** NN forecasts vary a lot across seeds; averaging reduces variance (an ensemble).
**Q: Does it matter?** See `results/robustness/nn_seeds.md` (1 vs 5 vs 10 seeds).

## R²_oos

**What.** `1 − Σ(r − forecast)² / Σ(r − historical mean)²`, out of sample.
**Why.** Positive = beats the constant-premium benchmark.
**Q: Why can R²_oos be negative?** The model can do worse than the mean out of sample.

## Clark–West test

**What.** Tests whether a model that nests the benchmark has lower MSPE, correcting for the
noise from estimating extra parameters. One-sided; Newey–West HAC with 12 lags because
of overlapping returns.
**Q: Why not DM against the mean?** DM is biased against the larger model in nested
comparisons; CW corrects that.

## Diebold–Mariano

**What.** Tests equal squared-error loss of two forecasts; used for pairwise comparisons
(best NN vs best tree vs best linear vs CP). HAC with 12 lags.

## CER (certainty-equivalent return)

**What.** A mean-variance investor (risk aversion 5) puts weight
`w = (forecast + ½σ²)/(γσ²)` (capped to [−1, 2]) on the bond and the rest in the 1-year
bond. CER = average return − γ/2·variance: the risk-free return that makes the investor
equally happy. Gain = CER(model) − CER(constant premium).
**Q: Is a 1% CER gain big?** It is what the investor would pay per year to switch to the
model's forecasts.

## Strategy construction

**What.** Each month a new tranche is opened with the model's weight and held 12 months;
the live position is the average of the last 12 weights. Monthly returns, Sharpe,
drawdown, turnover, and returns net of 2/5/10 bp transaction costs.
**Why.** Signals are monthly but horizons are annual; staggering avoids double counting.
**Q: Are costs realistic?** Treasury/Bund futures cost ~1 bp; 2–10 bp per unit traded is
conservative.

## Robustness

* **Sub-periods** (1989–2007, 2008–2018 zero lower bound, 2019–latest): stability over
  regimes.
* **Refit monthly vs annually:** cheaper estimation barely changes results (see table).
* **Macro lagged one month:** guards against using data before publication.
* **GSW vs Liu–Wu yields:** data-source sensitivity.
* **Rolling 20-year window:** structural change.
* **γ = 3, 5, 10 and costs 2/5/10 bp:** economic-value sensitivity.

## Germany extension

**What.** Same models on Bund yields since the 1970s; cross-market transfer (train on the
US, predict Germany and vice versa); macro-augmented models with the German EA-MD-QD
panel (only from ~2000, so few observations; `n_train_first` is reported) and with US
macro as a global proxy over the long sample.
**Q: Why are German macro results weak/noisy?** Short sample: ~10 years of training at the
first forecast, overlapping returns, so low statistical power. Stated explicitly.
**Q: Regime changes?** Bundesbank → ECB (1999), negative rates and QE (2014–2021): see
`results/robustness/DE_subperiods.md`.

## Implementation risks

Overfitting (small sample, many predictors) → validation-based tuning, early stopping,
penalties, seed averaging, out-of-sample tests only. Data limitations → vintages,
revisions, short German macro panel. Compute → NN ensembles are the bottleneck; runtime
per stage in `results/runtime_log.json`. Model risk and regulation → ML signals in
investment decisions fall under model-risk-management expectations (validation,
documentation, explainability; e.g. SR 11-7 in the US, EU AI Act / ESMA guidance in
Europe); permutation importance by macro group supports explainability.

---

## The 10 most likely questions (short answers)

1. **How do you avoid look-ahead bias with overlapping returns?** Train only on returns
   realised by the forecast date (rows ≤ T−12), embargo between train and validation,
   scaling on the usable window only (no test-period data); unit tests.
2. **Why should ML beat Cochrane–Piazzesi?** Nonlinearities and macro information the
   forward curve does not span; we test it out of sample with CW and DM.
3. **Do you replicate the paper's numbers?** Table R3 puts ours next to theirs and explains
   gaps (vintage, refit frequency, grids, seeds).
4. **Is the R²_oos economically meaningful?** CER gains and the timing strategy (Sharpe,
   drawdown, net of costs) answer this.
5. **Is the NN better than a penalised linear model?** DM matrix and Tables R1/R2.
6. **Why seed averaging?** NN forecasts are unstable across initialisations; averaging
   reduces variance; robustness table shows the effect.
7. **Which macro information matters?** Permutation importance by group (figure and table).
8. **Does it work after the paper (2019–2024)?** Post-2018 tables; 2022 is a stress test.
9. **Does it work for Germany?** German tables; macro results flagged as low power.
10. **What are the main limitations?** Small overlapping sample, data revisions, short
    German macro panel, compute cost, model risk/explainability.
