# Testing record
Environment used for these runs: Linux, Python 3.12, numpy, pandas, scipy, scikit-learn. **Streamlit and Plotly were not installed there.**

## Executed and passed
| Check | Command | Result |
|---|---|---|
| 37 unit tests: data (both supplied CSV formats agree, duplicates, bad prices, missing-value policies), returns, GBM estimation, Cholesky and repair, shock covariance vs target, positive/reproducible/chunk-invariant paths, GBM mean, constant-weight portfolio simulation, weights/cap, portfolio variance, risk contributions, VaR/ES hand examples, z-values, horizon returns, parametric formula, MC vs parametric, Sharpe/drawdown, optimizer vs closed form, cap/infeasible cases, efficient frontier, no look-ahead in backtest, Kupiec, ML target alignment, features use only the past, chronological split with gap, ML training and fixed-seed repeatability, insufficient-data refusal | `python -m unittest discover -s tests -v` | 37/37 passed |
| 23 smoke scenarios: every page, long-format data, upload, bad upload, single asset, infeasible cap, invalid weights, Ledoit-Wolf, manual drift/volatility, custom correlation, 1-day MC, parametric backtest | `python tests/smoke_run.py` | 23/23 passed. **Uses a stub of Streamlit and Plotly**, so it finds Python errors in the app logic only |
| Speed and memory (this machine) | ad hoc | 20,000-path 10-day MC: 0.03 s; 5,000 paths x 252 days x 10 assets: 0.25 s; Random Forest training: 0.5 s; peak memory about 270 MB |

## NOT RUN (please check on your laptop)
- The real Streamlit app in a browser (layout, colours, widget behaviour).
- Real Plotly rendering of the charts.
- Windows 10 / PowerShell installation.
- Screenshots (none were generated).

Fill in after you run the app: ____ pages opened without error; ____ charts displayed; ____ notes.
