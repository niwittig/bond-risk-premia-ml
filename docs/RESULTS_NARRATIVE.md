## 7. Narrative (written by hand after the full run, 2026-12-08)

Every number below is copied from a file in `results/` (file named in brackets). "EW" is
the equally weighted portfolio of the 2, 3, 4, 5, 7 and 10-year bonds. R²_oos is measured
against the historical-mean (expectations hypothesis) forecast; stars and p-values are
Clark–West.

### 7.1 Five key findings

1. **The paper's headline result does not replicate under a leak-free recursive design.**
   Over 1990–2018 every yields-only model has a negative EW R²_oos (best: NN 3 layers
   −5.6%, Lasso −13.4%, PCR(3) −14.8%), against +23.0% for the paper's NN 1 layer (3)
   and +17.9% for its extra trees. With macro data the best model is the elastic net at
   −3.6% (10-year bond: +7.0%, Clark–West p < 0.01); the group-ensemble network is at
   −15.7% versus +34.0% in BBT. Across the 140 model × maturity cells with a paper value
   our R²_oos is on average 29.4 pp lower and higher in only 7 cells
   [`tables/R1_us_r2oos_yields`, `tables/R2_us_r2oos_macro`, `tables/R3_replication_fidelity`].
2. **The qualitative ranking partly survives: macro information helps.** Adding FRED-MD
   raises the EW R²_oos of every penalised regression (ridge −35.4% → −12.1%, lasso
   −13.4% → −7.1%, elastic net −17.6% → −3.6%) and makes their forecasts significantly
   informative in the Clark–West sense (p < 0.05 at all maturities for ridge and elastic
   net), which is BBT's second claim in a weaker form. Non-linear models do not beat
   penalised linear ones on our data [`tables/R2_us_r2oos_macro`].
3. **A look-ahead in the overlapping 12-month targets explains a large part of the gap.**
   Training on targets that are not yet realised at the forecast origin (and dropping the
   embargo) raises the EW R²_oos of the macro random forest from −20.2% to −2.1%, of the
   group-ensemble NN from −15.7% to −1.9%, and of the yields-only elastic net from −17.6%
   to +1.8% (10-year: +7.2%). It does not reach the paper's values, so vintage and
   implementation differences matter too; we do not claim the paper contains such a leak
   [`robustness/lookahead_diagnostic`].
4. **No economic value for a mean-variance investor in 1990–2018.** At γ = 5 every model
   except the dense macro NN (+0.29% p.a. EW, not significant) has a negative CER gain
   against the historical mean; the yields-only NNs lose 0.9–2.0% p.a. (EW). In the
   staggered 10-year timing strategy the group-ensemble NN has the highest Sharpe ratio
   of the model strategies (0.34) but stays below buy-and-hold (0.52) [`tables/CER_us`,
   `tables/strategy_us_10y`, `robustness/cer_gamma`].
5. **Germany: the same picture, with regime dependence.** On the Bundesbank curve
   (realisations 1990–2026) all yields-only models are negative (best NN 3 layers −12.9%
   EW). Predictability appears only in recent regimes: in 2014–2021 the NN 1 layer
   reaches +20.4% EW and the elastic net +16.5%, and from 2022 CP and PCR(3) reach about
   +26% EW. Forward-rate models trained on German data predict US returns better than the
   US historical mean (NN 1 layer +7.5% EW, elastic net +6.3% EW, both p < 0.05), but
   US-trained models do not beat the German historical mean (best: elastic net −1.5% EW).
   The transfer benchmark is the target market's own historical mean; versions before
   2026-12-08 used the training market's mean by mistake (fixed in `src/forecast.py`)
   [`tables/DE_r2oos_yields`, `robustness/DE_subperiods`, `tables/DE_cross_market`].

### 7.2 Five limitations

1. **Data vintages.** Liu–Wu yields are the 2025 release and FRED-MD is the 2019-01 vintage
   with 120 balanced series (BBT: 128); both differ from BBT's files. With GSW yields
   the group-ensemble NN improves to −5.3% EW but remains negative [`robustness/yield_source`].
2. **Compute-driven deviations, and why they do not explain the gap.** Our main runs
   re-estimate trees and NNs every 12 months (BBT: monthly) and train NNs with Adam, no
   batch normalisation and at most 500 epochs. Re-estimating the two main networks with the
   paper's own settings (SGD with Nesterov momentum, batch normalisation, up to 1000 epochs,
   monthly re-estimation, hyperparameters re-tuned every 5 years) makes them *worse*: the
   group-ensemble NN goes from −15.7% to −20.7% EW and the NN 1 layer (3) from −18.5% to
   −39.6%. Monthly refitting helps ridge by about 7 pp (−42.2% annual vs −35.4% monthly).
   So these shortcuts cannot account for the 30–50 pp gap to the paper
   [`robustness/nn_bbt_training`, `robustness/refit_frequency`].
3. **Network instability and an influential outlier.** NN results move by several points
   with the number of seeds averaged (group ensemble: −26.3% with 1 seed, −31.3% with 5,
   −15.7% with 10). The macro panel contains one extreme observation: nonborrowed reserves
   (NONBORRES) in February 2008, several hundred training standard deviations from its
   mean after the McCracken–Ng transformation. Because of it, the group-ensemble NN's
   permutation importance is meaningless (permuting money & credit moves the outlier into
   other months: a 127 pp "drop"), so we interpret importance with the random forest
   instead: forward rates (3.2 pp drop in R²_oos) and housing (1.7 pp) matter most out of
   sample; by SHAP the forest leans on interest/exchange rates, labour market, housing and
   forward rates [`robustness/nn_seeds`, `tables/importance_rf_us.csv`, `tables/shap_rf_us.csv`,
   `figures/fig_importance_groups_us.png`].
4. **Low power after 2018 and in the German macro sample.** 2019–2025 contains about seven
   non-overlapping annual returns; the German EA-MD-QD panel starts in 2000, so the first
   macro forecast is made in 2009 with 97 training targets [`tables/EXT_us_post2018_r2oos`,
   `tables/DE_macro_short_sample`].
5. **Real-time issues and costs.** Macro data are revised (lagging them by one month barely
   changes results: elastic net −3.6% → −4.7% EW); trading costs are modelled per unit
   traded only and are negligible at the turnover we observe [`robustness/macro_lag`,
   `tables/strategy_us_10y`].

### 7.3 US after the paper (2019–2025)

On returns realised from 2019-01, which include the 2022 rate shock, the macro random
forest is the only model with a positive EW R²_oos (+4.6%, significant at the 2–4-year
maturities); the group-ensemble NN is at −3.6% but delivers the largest CER gain (+3.16%
p.a. EW at γ = 5). Short-maturity
yields-only models do well at 2 years (PCR(3) +12.9%) and badly at 10 years
[`tables/EXT_us_post2018_r2oos`, `tables/EXT_us_post2018_cer`].

### 7.4 Germany

Bund excess returns are as hard to forecast as US ones over the full sample. The
EA-MD-QD macro panel adds little: the random forest reaches −0.5% EW (+11.2% at 2 years)
and the small group-ensemble NN −6.5%, while the elastic net overfits (−56.0%). Using
US FRED-MD as a global macro proxy over the long sample gives the elastic net −0.7% EW
(significant at 5–10 years). CER gains for German bonds are negative for all models except
the elastic net at 10 years (+0.46% p.a.) [`tables/DE_macro_short_sample`,
`tables/DE_usmacro_proxy`, `tables/DE_cer`].

### 7.5 Suggested figures

- Manuscript: `fig_talk_r2_us.png` (R²_oos by model, yields vs macro), `fig_cssed_us_10y.png`
  (when models beat the mean), `fig_talk_de_vs_us.png` (Germany vs US), plus Table R3
  (fidelity) and the look-ahead diagnostic table.
- Two-minute talk: one slide with Table R3's EW column (paper vs ours), one with the
  look-ahead diagnostic, one with `fig_talk_de_vs_us.png`.

### 7.6 Facts for the abstract

Sample 1971:08–2018:12 (US replication), forecasts from 1989:01, 348 monthly forecasts;
extension to 2025:12 (US) and 1972:09–2026:11 (Germany). Best US EW R²_oos: −3.6%
(elastic net with macro) vs +34.0% reported for BBT's best model. Look-ahead in training
targets raises the macro NN's EW R²_oos by about 14 pp. No model earns a significant
positive CER gain at γ = 5 in 1990–2018.
