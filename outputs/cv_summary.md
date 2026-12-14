### Aug - non-outlier rows

| model                                               |    MAE |   RMSE |   MAPE |   MedAPE |   Bias_pct |
|:----------------------------------------------------|-------:|-------:|-------:|---------:|-----------:|
| 1. median rate/mile by equipment                    | 193.22 | 292.46 |   8.2  |     7.09 |       0.35 |
| 2. ridge on log features                            |  71.31 |  96.2  |   3.24 |     2.91 |      -2.22 |
| 3. LightGBM, raw (no cleaning, no trend)            |  68.26 |  94.85 |   3.2  |     2.7  |      -2.26 |
| 4. LightGBM + outlier removal                       |  61.47 |  82.97 |   2.94 |     2.58 |      -2.29 |
| 5. FINAL: LightGBM + outlier removal + linear trend |  46.22 |  64.57 |   2.16 |     1.76 |      -0.34 |

### Aug - all rows

| model                                               |    MAE |   RMSE |   MAPE |   MedAPE |   Bias_pct |
|:----------------------------------------------------|-------:|-------:|-------:|---------:|-----------:|
| 1. median rate/mile by equipment                    | 240.95 | 667.55 |  10.5  |     7.2  |       1.79 |
| 2. ridge on log features                            | 120.96 | 622.33 |   5.58 |     2.95 |      -0.77 |
| 3. LightGBM, raw (no cleaning, no trend)            | 117.94 | 622.01 |   5.53 |     2.75 |      -0.83 |
| 4. LightGBM + outlier removal                       | 111.22 | 619.86 |   5.28 |     2.62 |      -0.86 |
| 5. FINAL: LightGBM + outlier removal + linear trend |  96.19 | 615.23 |   4.56 |     1.8  |       1.12 |

### Sep - non-outlier rows

| model                                               |    MAE |   RMSE |   MAPE |   MedAPE |   Bias_pct |
|:----------------------------------------------------|-------:|-------:|-------:|---------:|-----------:|
| 1. median rate/mile by equipment                    | 177.76 | 259.88 |   8.09 |     6.8  |      -1.43 |
| 2. ridge on log features                            | 120.71 | 165.24 |   4.86 |     4.66 |      -4.52 |
| 3. LightGBM, raw (no cleaning, no trend)            | 107.44 | 145.35 |   4.36 |     4.16 |      -4.24 |
| 4. LightGBM + outlier removal                       | 108.99 | 140.69 |   4.47 |     4.36 |      -4.44 |
| 5. FINAL: LightGBM + outlier removal + linear trend |  46.2  |  73.13 |   1.87 |     1.51 |      -0.97 |

### Sep - all rows

| model                                               |    MAE |   RMSE |   MAPE |   MedAPE |   Bias_pct |
|:----------------------------------------------------|-------:|-------:|-------:|---------:|-----------:|
| 1. median rate/mile by equipment                    | 227.23 | 657.01 |  10.04 |     6.93 |      -0.38 |
| 2. ridge on log features                            | 171.19 | 640.22 |   6.79 |     4.72 |      -3.49 |
| 3. LightGBM, raw (no cleaning, no trend)            | 157.99 | 632.34 |   6.31 |     4.19 |      -3.21 |
| 4. LightGBM + outlier removal                       | 159.49 | 631.89 |   6.41 |     4.39 |      -3.42 |
| 5. FINAL: LightGBM + outlier removal + linear trend |  97.46 | 615.04 |   3.91 |     1.53 |       0.09 |

### Oct - non-outlier rows

| model                                               |    MAE |   RMSE |   MAPE |   MedAPE |   Bias_pct |
|:----------------------------------------------------|-------:|-------:|-------:|---------:|-----------:|
| 1. median rate/mile by equipment                    | 172.96 | 257.53 |   8.1  |     6.57 |      -1.85 |
| 2. ridge on log features                            |  83.75 | 110.93 |   3.91 |     3.4  |      -3.26 |
| 3. LightGBM, raw (no cleaning, no trend)            |  74.77 | 100.74 |   3.41 |     3.12 |      -2.92 |
| 4. LightGBM + outlier removal                       |  72.6  |  94.75 |   3.26 |     3.13 |      -3    |
| 5. FINAL: LightGBM + outlier removal + linear trend |  38.93 |  55.53 |   1.74 |     1.45 |      -0.56 |

### Oct - all rows

| model                                               |    MAE |   RMSE |   MAPE |   MedAPE |   Bias_pct |
|:----------------------------------------------------|-------:|-------:|-------:|---------:|-----------:|
| 1. median rate/mile by equipment                    | 231.31 | 683.88 |  10.93 |     6.73 |       0    |
| 2. ridge on log features                            | 143.72 | 658.11 |   6.78 |     3.45 |      -1.41 |
| 3. LightGBM, raw (no cleaning, no trend)            | 134.78 | 655.23 |   6.29 |     3.17 |      -1.08 |
| 4. LightGBM + outlier removal                       | 132.66 | 654.8  |   6.13 |     3.17 |      -1.18 |
| 5. FINAL: LightGBM + outlier removal + linear trend |  99.52 | 646.29 |   4.71 |     1.47 |       1.31 |

### Sep-Oct (2-month horizon, mimics Nov-Dec) - non-outlier rows

| model                                               |    MAE |   RMSE |   MAPE |   MedAPE |   Bias_pct |
|:----------------------------------------------------|-------:|-------:|-------:|---------:|-----------:|
| 1. median rate/mile by equipment                    | 175.01 | 258    |   8.09 |     6.67 |      -1.67 |
| 2. ridge on log features                            | 110.94 | 149.7  |   4.69 |     4.39 |      -4.33 |
| 3. LightGBM, raw (no cleaning, no trend)            |  99.39 | 133.69 |   4.17 |     4.02 |      -3.98 |
| 4. LightGBM + outlier removal                       | 101.19 | 129.35 |   4.25 |     4.17 |      -4.18 |
| 5. FINAL: LightGBM + outlier removal + linear trend |  42.02 |  64.3  |   1.78 |     1.45 |      -0.83 |

### Sep-Oct (2-month horizon, mimics Nov-Dec) - all rows

| model                                               |    MAE |   RMSE |   MAPE |   MedAPE |   Bias_pct |
|:----------------------------------------------------|-------:|-------:|-------:|---------:|-----------:|
| 1. median rate/mile by equipment                    | 229.01 | 670.6  |  10.49 |     6.8  |      -0.21 |
| 2. ridge on log features                            | 166.09 | 652.34 |   7.08 |     4.46 |      -2.89 |
| 3. LightGBM, raw (no cleaning, no trend)            | 154.54 | 646.44 |   6.57 |     4.07 |      -2.56 |
| 4. LightGBM + outlier removal                       | 156.36 | 646.52 |   6.64 |     4.2  |      -2.76 |
| 5. FINAL: LightGBM + outlier removal + linear trend |  98.03 | 631.55 |   4.29 |     1.48 |       0.64 |
