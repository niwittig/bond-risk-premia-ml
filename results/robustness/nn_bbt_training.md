**Main networks re-estimated with the paper's own training settings: SGD with Nesterov momentum, batch normalisation after the last ReLU layer, up to 1000 epochs, weights re-estimated every month, hyperparameters re-tuned every 5 years (BBT App. E.4, Table F.1). R2_oos (%), 1990:01-2018:12 realisations.**

|                                                                                    |       2y |       3y |       4y |       5y |       7y |      10y |       EW |   n_oos |   n_train_first |
|:-----------------------------------------------------------------------------------|---------:|---------:|---------:|---------:|---------:|---------:|---------:|--------:|----------------:|
| NN group ensemble [macro] - our settings (Adam, annual refit)                      | -30.3493 | -28.5827 | -17.7748 | -11.6015 | -10.8881 | -19.6625 | -15.6678 |     348 |             198 |
| NN group ensemble [macro] - BBT settings (SGD+Nesterov, batch norm, monthly refit) | -42.1892 | -22.7552 | -30.238  | -16.7728 | -17.807  | -13.659  | -20.7349 |     348 |             198 |
| NN 1 layer (3) [yields] - our settings (Adam, annual refit)                        | -18.3103 | -22.933  | -18.1775 | -16.773  | -15.3518 | -17.5373 | -18.511  |     348 |             198 |
| NN 1 layer (3) [yields] - BBT settings (SGD+Nesterov, batch norm, monthly refit)   | -53.4882 | -43.6251 | -44.4679 | -37.3389 | -35.9185 | -30.6352 | -39.5835 |     348 |             198 |
