**Diebold-Mariano statistics, US, EW portfolio: row vs column, positive = row more accurate (HAC 12 lags).**

|                                     | Cochrane-Piazzesi   | Best linear: Lasso   | Best tree: Boosted trees (macro)   | Best NN yields: NN 3 layers (3-3-3)   | Best NN macro: NN group ensemble   |
|:------------------------------------|:--------------------|:---------------------|:-----------------------------------|:--------------------------------------|:-----------------------------------|
| Cochrane-Piazzesi                   |                     | -1.94*               | -1.84*                             | -2.12**                               | -2.09**                            |
| Best linear: Lasso                  | 1.94*               |                      | -0.14                              | -1.27                                 | 0.16                               |
| Best tree: Boosted trees (macro)    | 1.84*               | 0.14                 |                                    | -0.77                                 | 0.29                               |
| Best NN yields: NN 3 layers (3-3-3) | 2.12**              | 1.27                 | 0.77                               |                                       | 0.80                               |
| Best NN macro: NN group ensemble    | 2.09**              | -0.16                | -0.29                              | -0.80                                 |                                    |
