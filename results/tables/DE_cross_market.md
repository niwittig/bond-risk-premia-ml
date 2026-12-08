**Cross-market transfer: models estimated on one market's forward rates and excess returns, applied to the other market's forward rates. R2_oos (%) vs the target market's own historical mean.**

|                                                      | 2y      | 3y     | 4y      | 5y       | 7y      | 10y      | EW      |
|:-----------------------------------------------------|:--------|:-------|:--------|:---------|:--------|:---------|:--------|
| Trained on US -> forecast Germany: Cochrane-Piazzesi | -45.4** | -53.8  | -58.2   | -63.1    | -71.8   | -76.2    | -70.5   |
| Trained on US -> forecast Germany: PCR (3 PCs)       | -29.8** | -27.7* | -27.4   | -27.0    | -29.5   | -26.3*   | -29.8   |
| Trained on US -> forecast Germany: Elastic net       | 4.5**   | 3.6**  | 1.2**   | -3.9     | -8.4    | -13.9    | -3.8    |
| Trained on US -> forecast Germany: NN 1 layer (3)    | -11.0   | -17.1  | -12.1   | -14.1    | -13.5   | -14.8    | -14.3   |
| Trained on Germany -> forecast US: Cochrane-Piazzesi | -125.7  | -134.0 | -138.2* | -140.4** | -147.3* | -139.6** | -147.2* |
| Trained on Germany -> forecast US: PCR (3 PCs)       | -19.3*  | -19.9* | -20.9*  | -19.7*   | -17.8*  | -12.6**  | -18.4*  |
| Trained on Germany -> forecast US: Elastic net       | 6.4**   | 3.7**  | 1.7**   | 1.6**    | -1.5*   | -3.7     | 0.7*    |
| Trained on Germany -> forecast US: NN 1 layer (3)    | 1.8*    | 5.8**  | 0.9*    | 0.4*     | 3.3**   | -0.4*    | 2.0*    |
