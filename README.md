# RiskVision AI
**An Intelligent Stochastic Portfolio Risk Analysis and Decision Support System**
BS Mathematics, 7th semester, Stochastic Calculus. Educational tool, not investment advice.

> The built-in data is **synthetic** (fictional `PSX_SIM_` assets). It is **not** actual PSX data.

## 1. Run it on Windows 10 (VS Code + PowerShell)
1. Install Python 3.10 or newer from python.org (tick "Add Python to PATH"). Install VS Code and its *Python* extension.
2. Unzip the project. In VS Code: **File > Open Folder** and choose the `RiskVision_AI` folder.
3. Open the terminal: **Terminal > New Terminal** (PowerShell). Run these one by one:
```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```
The browser opens at `http://localhost:8501`. Stop the app with `Ctrl + C` in the terminal.
Next time, only activate the environment and run `streamlit run app.py`.

**Common problems**
- *"running scripts is disabled"* when activating: run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again.
- *`python` not found:* if the Python Launcher is installed, use `py -m venv .venv` instead (optional route). Then `py -m pip ...`.
- *`ModuleNotFoundError`:* the environment is not active (you should see `(.venv)` in the prompt). Activate it and run `pip install -r requirements.txt` again.
- In VS Code choose the interpreter: **Ctrl+Shift+P > Python: Select Interpreter > .venv**.

## 2. Using the app
Use the sidebar. Data source: two built-in synthetic files, or **Upload CSV** (wide: `Date` + one price column per asset; long: `Date, Ticker, Close`).
Pick 1-10 assets, equal or custom weights (must sum to 100%, or tick *Normalize*), the weight cap (default 20%), drift/volatility mode, paths (default 5,000) and seed.
Pages: Dashboard, Market Data, Stochastic Simulator, Multi-Asset Portfolio, Portfolio Optimization (with Efficient Frontier), Risk Analytics, Monte Carlo Engine, Risk Backtesting, AI Risk Intelligence, Mathematical Framework.

## 3. Folder tree
```
RiskVision_AI/
  app.py                 Streamlit app: sidebar, 10 pages
  requirements.txt       Python packages
  sample_config.json     Default scenario (reference)
  README.md  METHODOLOGY.md  PRESENTATION.md  TESTING.md
  .streamlit/config.toml Dark navy theme
  .vscode/settings.json  VS Code interpreter setting
  data/
    RiskVisionAI_Synthetic_Historical_Prices.csv   wide prices (default)
    RiskVisionAI_Synthetic_OHLCV_Long.csv          long OHLCV example
    RiskVisionAI_Dataset_README.txt                dataset notes
  src/
    data.py          load CSV, detect wide/long, validate, missing-value policy, returns
    stochastic.py    GBM parameters, correlation checks/repair, Cholesky, correlated GBM, Brownian motion
    portfolio.py     weights, cap check, portfolio return/variance, risk contributions
    risk.py          Historical/Parametric/Monte Carlo VaR, ES, Sharpe, drawdown
    optimization.py  minimum-variance optimizer, efficient frontier
    backtesting.py   rolling VaR backtest, Kupiec test
    ml_models.py     Random Forest classifier and regressor
    charts.py  ui.py  framework.py   Plotly charts, theme/KPI helpers, formula cards
  tests/
    test_*.py        37 unit tests (formulas, data, optimizer, backtest, ML)
    smoke_run.py     page-by-page smoke test using a Streamlit/Plotly stub
```
Run the tests: `python -m unittest discover -s tests -v`, and `python tests/smoke_run.py`.

## 4. Key decisions
- **Portfolio:** constant weights (rebalanced daily) everywhere, so Historical, Parametric, Monte Carlo, backtest and AI are comparable.
- **Loss** = V0 - V_T (positive = loss). VaR = quantile of losses; ES = mean of losses at or above VaR.
- **Missing data:** never filled silently. You choose reject, complete-case, or limited forward fill.
- **Correlation matrix not positive definite:** repaired by eigenvalue clipping and the change is shown. Never silent.
- **Manual drift/volatility** are scenario assumptions, not forecasts. "Both" (Historical vs Manual) is a comparison on the simulator page.

## 5. Limitations
GBM has constant drift and volatility, normal shocks and no jumps. Real markets have fat tails, volatility clustering and illiquidity. Backtesting is 1-day only. AI models are small and trained on synthetic or user data; their outputs are estimates. No live PSX data is used.
