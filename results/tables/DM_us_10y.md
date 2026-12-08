**Diebold-Mariano statistics, US, 10-year bond: row vs column, positive = row more accurate (HAC 12 lags).**

|                                     | Cochrane-Piazzesi   | Best linear: Lasso   | Best tree: Boosted trees (macro)   | Best NN yields: NN 3 layers (3-3-3)   | Best NN macro: NN group ensemble   |
|:------------------------------------|:--------------------|:---------------------|:-----------------------------------|:--------------------------------------|:-----------------------------------|
| Cochrane-Piazzesi                   |                     | -2.16**              | -2.17**                            | -2.40**                               | -1.82*                             |
| Best linear: Lasso                  | 2.16**              |                      | -0.56                              | -1.07                                 | 0.14                               |
| Best tree: Boosted trees (macro)    | 2.17**              | 0.56                 |                                    | -0.60                                 | 0.51                               |
| Best NN yields: NN 3 layers (3-3-3) | 2.40**              | 1.07                 | 0.60                               |                                       | 0.73                               |
| Best NN macro: NN group ensemble    | 1.82*               | -0.14                | -0.51                              | -0.73                                 |                                    |
