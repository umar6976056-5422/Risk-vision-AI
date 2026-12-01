# RiskVision AI — Synthetic Historical Dataset

## Files
1. `RiskVisionAI_Synthetic_Historical_Prices.csv`
   - Wide-format daily adjusted-close-like price panel.
   - One row per business day and one column per simulated asset.
   - Columns: Date, PSX_SIM_01 ... PSX_SIM_10.
   - Recommended primary input for the RiskVision AI application.

2. `RiskVisionAI_Synthetic_OHLCV_Long.csv`
   - Long-format simulated OHLCV observations.
   - Columns: Date, Ticker, Sector, Open, High, Low, Close, Volume.
   - Useful for testing a more flexible CSV upload workflow.

## Important data disclosure
These are entirely synthetic, computer-generated demonstration data with PSX-style fictional asset identifiers.
They are NOT actual Pakistan Stock Exchange prices, actual company securities, or investment recommendations.
Do not label them as live or historical PSX market data in the application.
Display a clear `Synthetic Demonstration Data` badge whenever this dataset is selected.

## Dataset characteristics
- Date range: 2023-11-27 through 2026-11-27 (business-day calendar).
- 10 fictional assets across illustrative sectors.
- Correlated daily log-return process with differing annualized drift/volatility assumptions.
- Fixed random seed for reproducibility.
- Prices are positive by construction.

## Import guidance
- Parse `Date` as a date and sort ascending.
- Check duplicate dates, missing values, non-positive prices, and insufficient history.
- For price-panel input, calculate returns from prices; do not treat price levels as returns.
- Do not forward-fill large gaps silently. Report missingness and ask for a deliberate policy.
- The included data is for software demonstration, testing, and classroom explanation only.
