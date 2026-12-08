**DIAGNOSTIC. R2_oos (%) when models are (wrongly) trained on 12-month targets that are not yet realised at the forecast origin and without the embargo, next to the main, leak-free results. Measures how much an overlapping-target look-ahead would inflate R2_oos.**

|                                                  |       2y |        3y |        4y |         5y |         7y |         10y |        EW |   n_oos |   n_train_first |
|:-------------------------------------------------|---------:|----------:|----------:|-----------:|-----------:|------------:|----------:|--------:|----------------:|
| PCR (3 PCs) [yields] - no look-ahead (main)      | -39.2331 | -30.1426  | -23.393   | -16.046    | -11.4077   |  -2.40627   | -14.805   |     348 |             198 |
| Elastic net [yields] - no look-ahead (main)      | -15.206  | -14.8851  | -15.2257  | -19.5408   | -20.2536   | -17.1627    | -17.5753  |     348 |             198 |
| Random forest [yields] - no look-ahead (main)    | -20.9481 | -17.2136  | -15.8247  | -13.9637   | -14.0689   | -12.2604    | -15.429   |     348 |             198 |
| NN 1 layer (3) [yields] - no look-ahead (main)   | -18.3103 | -22.933   | -18.1775  | -16.773    | -15.3518   | -17.5373    | -18.511   |     348 |             198 |
| PCR (3 PCs) [yields] - WITH look-ahead           | -19.0535 | -12.3807  |  -8.11297 |  -2.86318  |   0.275103 |   7.05716   |  -2.16703 |     348 |             209 |
| Elastic net [yields] - WITH look-ahead           | -13.2273 |  -8.74406 |  -2.1917  |   0.895104 |   1.72475  |   7.24295   |   1.77314 |     348 |             209 |
| Random forest [yields] - WITH look-ahead         | -18.4921 | -15.9375  | -14.5051  | -12.3381   | -11.7395   |  -9.6379    | -13.2673  |     348 |             209 |
| NN 1 layer (3) [yields] - WITH look-ahead        | -14.8348 | -14.1191  | -13.3051  | -13.571    | -13.6924   | -16.5179    | -15.3914  |     348 |             209 |
| Random forest [macro] - no look-ahead (main)     | -37.644  | -29.4295  | -24.2825  | -19.7325   | -16.5289   | -12.9759    | -20.2153  |     348 |             198 |
| NN group ensemble [macro] - no look-ahead (main) | -30.3493 | -28.5827  | -17.7748  | -11.6015   | -10.8881   | -19.6625    | -15.6678  |     348 |             198 |
| Random forest [macro] - WITH look-ahead          | -12.5748 |  -7.40374 |  -3.93255 |  -1.16109  |  -0.520094 |  -0.0911562 |  -2.12924 |     348 |             209 |
| NN group ensemble [macro] - WITH look-ahead      | -11.2662 |  -8.84223 |  -3.03307 |  -2.8355   |  -2.60779  |   0.579715  |  -1.91078 |     348 |             209 |
