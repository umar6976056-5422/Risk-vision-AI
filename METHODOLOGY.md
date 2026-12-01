# Methodology (short)
**Problem.** How much could a portfolio lose over 1 or 10 trading days, and how can the mix of assets reduce that risk?

**Data.** Daily prices (wide or long CSV). Returns are computed from prices: log returns r = ln(P_t/P_{t-1}) for GBM, simple returns for the portfolio. 252 trading days per year.

**Model.** Each asset follows GBM: dS = mu S dt + sigma S dW. The exact step is S(t+dt) = S(t) exp[(mu - 0.5 sigma^2) dt + sigma sqrt(dt) eps]. Shocks of different assets are correlated using the Cholesky factor L of the correlation matrix (eps = L z). mu = 252(mean r + 0.5 var r), sigma = sd(r) sqrt(252). Manual values are allowed as scenarios.

**Portfolio.** Constant weights w. mu_p = w'mu, variance = w' Sigma w, Sigma_ij = rho_ij sigma_i sigma_j. Risk contributions add up to portfolio volatility.

**Risk measures.** Loss L = V0 - V_T. Historical VaR: quantile of past (overlapping) 1- and 10-day compounded portfolio losses. Parametric VaR: V(z sigma sqrt(T) - mu T), z = 1.2816/1.6449/2.3263. Monte Carlo VaR: quantile of simulated losses (full 10-day paths, 5,000 by default). ES = mean loss at or above VaR.

**Optimization.** Minimize w' Sigma w with sum w = 1, 0 <= w <= cap (default 20%), solved with SLSQP; results are verified before they are shown. The efficient frontier minimizes variance for a grid of target returns.

**Backtesting.** Each day's VaR uses only the previous N days (default 250). Exceptions are counted and tested with the Kupiec test. A good result does not prove the model is valid.

**AI.** Features come from past returns only (lags, rolling mean/volatility, drawdown). Classifier: Low/Medium/High risk class from future 10-day volatility, thresholds from the training period's 33rd/67th percentiles. Regressor: future 10-day realized volatility. Chronological 70/30 split with a 10-day gap, fixed seed, comparison with simple baselines. Metrics are always computed on the test set.

**Limits.** See the README.
