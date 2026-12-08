# S&P 500 Trading with XGBoost

A daily long/cash trading strategy on the S&P 500 index. An XGBoost regressor predicts the next-day log return from lagged return-based features plus a market-regime signal. The strategy is invested when the prediction is positive and in cash otherwise. It is tuned on a validation window and evaluated out-of-sample against buy-and-hold.

## Method

| Item | Choice |
|---|---|
| Data | S&P 500 (`^GSPC`) daily adjusted close, 2016-01-04 to 2025-12-31 (via `yfinance`) |
| Features | 15 return-based features + the `jump` market regime |
| Look-ahead control | All features are lagged; the regime is shifted one day |
| Target | Next-day log return |
| Model | `XGBRegressor`, `reg:squarederror`, validation metric RMSE, `tree_method="hist"`, `random_state=42` |
| XGBoost version | 3.0.4 |
| Trading rule | Invest if predicted next-day return > 0, otherwise hold cash |

**Splits**

| Set | Period | Rows |
|---|---|---|
| Train | 2016-01-01 to 2022-12-31 | 1,752 |
| Validation | 2023-01-01 to 2024-06-30 | 374 |
| Test | 2024-07-01 to 2025-12-31 | 378 |

**Features** (built in `features.py`): 15 features from Nystrup et al. (2020). One additional feature (market regime Jump model) from `market_regime.csv` is used.


**Hyperparameter grid** (432 combinations, selected by lowest validation RMSE)

| Parameter | Values |
|---|---|
| `n_estimators` | 100, 200, 300 |
| `learning_rate` | 0.01, 0.05, 0.1 |
| `max_depth` | 2, 3, 4 |
| `subsample` | 0.4, 0.6, 0.8, 1.0 |
| `colsample_bytree` | 0.4, 0.6, 0.8, 1.0 |

**Selected parameters:** `n_estimators=100`, `learning_rate=0.05`, `max_depth=2`, `subsample=0.4`, `colsample_bytree=0.8` (validation RMSE 0.007766).

## Results (test period, 2024-07-01 to 2025-12-31)

| Metric | Strategy | Buy & hold |
|---|---|---|
| Total return | 29.62% | 25.36% |
| Annualized return | 18.88% | 16.27% |
| Annualized volatility | 16.08% | 17.36% |
| Sharpe ratio | 1.16 | 0.95 |
| Max drawdown | -14.75% | -18.90% |
| Win rate | 57.22% | 57.67% |

## Repository layout

| File | Purpose |
|---|---|
| `main.ipynb` | End-to-end workflow: data and splits, tuning, backtest, top-5 table, feature importance, plots, tree visualizations |
| `features.py` | `IndicatorConstruction` (feature engineering) and `DataSpliter` (train/valid/test split) |
| `script.py` | `Strategy`: model training, grid-search tuning, backtest, performance metrics |
| `plot.py` | `Plotter` helpers and shared plot styling |
| `dataloader.py` | Downloads S&P 500 prices with `yfinance` and writes `snp500.csv` |
| `snp500.csv` | S&P 500 daily close |
| `market_regime.csv` | Daily regime labels (`hmm`, `kmeans`, `jump`) |
| `tuning_result.csv` | Validation RMSE for every grid combination |
| `param_analysis.csv` | Tuning results plus validation/test Sharpe and test return per combination |
| `test_performance.csv` | Final test metrics, strategy vs. buy & hold |

## Notebook outputs

1. Hyperparameter sensitivity heatmaps (validation RMSE)
2. Test-period backtest: cumulative return and drawdown vs. buy & hold
3. Hyperparameter analysis: validation RMSE vs. test return and Sharpe for all 324 models
4. Convergence: best validation RMSE by number of trees
5. Feature importance (gain) of the chosen model
6. All trees of the chosen model (requires Graphviz)

## Getting started

```bash
pip install xgboost==3.0.4 pandas numpy matplotlib seaborn yfinance graphviz jupyter
# Graphviz binaries are also needed for the tree plots, e.g. `brew install graphviz`

python dataloader.py   # optional: refresh snp500.csv
jupyter notebook main.ipynb
```

The CSV inputs are already included, so the notebook runs without re-downloading data. Running the full grid trains 324 models.
