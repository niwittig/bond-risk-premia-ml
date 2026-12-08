**Cross-market transfer: models estimated on one market's forward rates and excess returns, applied to the other market's forward rates. R2_oos (%) vs the target market's own historical mean.**

|                                                      | 2y       | 3y      | 4y      | 5y      | 7y      | 10y     | EW      |
|:-----------------------------------------------------|:---------|:--------|:--------|:--------|:--------|:--------|:--------|
| Trained on US -> forecast Germany: Cochrane-Piazzesi | -35.7*** | -45.1** | -51.8** | -59.2** | -69.6*  | -76.7   | -66.6*  |
| Trained on US -> forecast Germany: PCR (3 PCs)       | -21.2*** | -20.5** | -22.3** | -24.0** | -27.8** | -26.7** | -26.8** |
| Trained on US -> forecast Germany: Elastic net       | 10.9**   | 9.0**   | 5.2**   | -1.4**  | -6.9*   | -14.2*  | -1.5**  |
| Trained on US -> forecast Germany: NN 1 layer (3)    | -3.7*    | -10.4   | -7.5    | -11.3   | -12.1   | -15.1   | -11.7   |
| Trained on Germany -> forecast US: Cochrane-Piazzesi | -115.5   | -122.0  | -125.8  | -127.4  | -134.4  | -124.0  | -133.2  |
| Trained on Germany -> forecast US: PCR (3 PCs)       | -13.9*   | -13.8   | -14.6   | -13.2   | -11.6   | -5.2*   | -11.7   |
| Trained on Germany -> forecast US: Elastic net       | 10.7**   | 8.6**   | 6.8**   | 6.9**   | 3.8**   | 3.1*    | 6.3**   |
| Trained on Germany -> forecast US: NN 1 layer (3)    | 6.2**    | 10.6**  | 6.0**   | 5.8**   | 8.3**   | 6.1**   | 7.5**   |
