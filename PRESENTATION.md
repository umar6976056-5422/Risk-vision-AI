# 5-minute presentation guide

## Script (about 5 minutes)
**1. Problem (30 s).** "Investors need to know how much they can lose. RiskVision AI measures that for a portfolio of up to 10 stocks, using stochastic calculus. The data is synthetic, PSX-style, and clearly labelled."

**2. Mathematics (90 s).** "A stock price follows Geometric Brownian Motion: dS = mu S dt + sigma S dW. W is Brownian motion: it starts at zero, has independent normal increments and continuous paths. Using Ito's Lemma on ln S gives the exact solution, with the extra term minus half sigma squared, the Ito correction. Stocks move together, so I use the Cholesky factor of the correlation matrix to make the random shocks correlated."
*(Show: Stochastic Calculus Simulator, fan chart; Brownian motion demo tab.)*

**3. Risk measures (60 s).** "Loss is initial value minus final value. VaR at 95% is the loss we expect to exceed only 5% of the time. Expected Shortfall is the average loss when that happens. I compute three versions: Historical, Parametric (normal formula) and Monte Carlo with 5,000 simulated 10-day paths."
*(Show: Risk Analytics table, Monte Carlo Engine loss histogram.)*

**4. Optimization (45 s).** "I find the lowest-risk mix with a 20% cap per stock. Diversification lowers risk because stocks are not perfectly correlated. The efficient frontier shows the best return for each risk level."
*(Show: Portfolio Optimization, current vs optimized weights, frontier.)*

**5. Backtesting and AI (60 s).** "To check VaR honestly, I use only past data each day and count exceptions. The Kupiec test compares the exception rate with 5%. Two Random Forests estimate the risk class and future volatility. They are trained on the past and tested on the most recent 30% of days, and I compare them with simple baselines."
*(Show: Risk Backtesting chart, AI Risk Intelligence metrics.)*

**6. Limits and conclusion (30 s).** "GBM assumes constant volatility and no jumps. Real markets have fat tails. These are estimates, not advice. The app gives a clear, reproducible way to see how stochastic models measure risk."

## Concepts in simple English
- **Brownian motion:** a random walk in continuous time. Each small step is a normal random number; steps are independent.
- **GBM:** price changes by a percentage each moment, plus random noise. So prices never go below zero.
- **Ito correction (-0.5 sigma squared):** random wiggles reduce the long-run growth of the log price. The drift of ln S is mu minus half sigma squared.
- **Cholesky:** a "square root" of the correlation matrix. Multiply independent random numbers by L to get correlated ones.
- **VaR:** a threshold. "5% of days are worse than this." It is not the worst possible loss.
- **Expected Shortfall:** the average loss on those worst days.
- **Minimum variance:** the mix of stocks with the smallest total risk. It uses covariances, not only each stock's own risk.
- **Random Forest:** many decision trees vote (classifier) or average (regressor). Training uses the past; testing uses later days.

## Questions your teacher may ask
- *Why minus half sigma squared?* Ito's Lemma: (dW)^2 = dt adds a second-order term to d ln S.
- *Why are three VaR methods different?* Historical uses real past tails; Parametric assumes normal; Monte Carlo uses the GBM model.
- *Does a good backtest prove the model?* No. It checks only how often VaR is exceeded.
- *Why Cholesky needs positive definite?* A covariance/correlation matrix must have positive eigenvalues, or no real "square root" exists. The app repairs it and tells you.
- *Is the AI reliable?* It is an estimate. We show test-set metrics and baselines; if data is too short, training is disabled.
