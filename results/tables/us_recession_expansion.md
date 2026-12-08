**Error analysis: R2_oos (%) in NBER recessions vs expansions (realisation month).**

|                                                      |   r2_oos_EW_pct |   r2_oos_10y_pct |   n_months |
|:-----------------------------------------------------|----------------:|-----------------:|-----------:|
| ('Cochrane-Piazzesi', 'Recession')                   |         -285.61 |          -379.09 |         34 |
| ('Cochrane-Piazzesi', 'Expansion')                   |          -24.9  |           -30.62 |        314 |
| ('Best linear: Lasso', 'Recession')                  |          -59.33 |          -135.39 |         34 |
| ('Best linear: Lasso', 'Expansion')                  |           -7.67 |            -8.85 |        314 |
| ('Best tree: Boosted trees (macro)', 'Recession')    |          -47.42 |           -60.08 |         34 |
| ('Best tree: Boosted trees (macro)', 'Expansion')    |           -7.59 |            -6.79 |        314 |
| ('Best NN yields: NN 3 layers (3-3-3)', 'Recession') |          -30.05 |           -40.68 |         34 |
| ('Best NN yields: NN 3 layers (3-3-3)', 'Expansion') |           -2.63 |            -3.5  |        314 |
| ('Best NN macro: NN group ensemble', 'Recession')    |         -157.43 |          -367.24 |         34 |
| ('Best NN macro: NN group ensemble', 'Expansion')    |            1.86 |             3.65 |        314 |
