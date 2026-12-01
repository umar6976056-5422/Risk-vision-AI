"""VaR, ES, Sharpe, drawdown. Loss = V0 - V_T (positive = loss). Portfolio = constant weights."""
from statistics import NormalDist
import numpy as np
import pandas as pd

CONFIDENCES = (0.90, 0.95, 0.99)
HORIZONS = (1, 10)


def z_value(alpha: float) -> float:
    return NormalDist().inv_cdf(alpha)      # 0.90 -> 1.2816, 0.95 -> 1.6449, 0.99 -> 2.3263


def var_es(losses, alpha: float):
    """VaR = alpha-quantile of losses (linear interpolation); ES = mean of losses >= VaR (ties included)."""
    losses = np.asarray(losses, float)
    if losses.size == 0:
        raise ValueError("No loss scenarios.")
    var = float(np.quantile(losses, alpha, method="linear"))
    return var, float(losses[losses >= var].mean())


def horizon_returns(port_ret: pd.Series, horizon: int) -> pd.Series:
    """Overlapping rolling compounded returns: prod(1 + r) - 1 over `horizon` days."""
    if horizon == 1:
        return port_ret.copy()
    lg = np.log1p(port_ret).rolling(horizon).sum().dropna()
    return np.expm1(lg)


def historical_var_es(port_ret: pd.Series, v0: float, alpha: float, horizon: int):
    hr = horizon_returns(port_ret, horizon)
    if len(hr) < 30:
        raise ValueError("Not enough history for historical VaR at this horizon.")
    return var_es(-v0 * hr.to_numpy(), alpha)


def parametric_var_es(mu_daily: float, sigma_daily: float, v0: float, alpha: float, horizon: int):
    """Normal model: VaR = V * (z * sigma * sqrt(T) - mu * T); ES = V * (sigma sqrt(T) phi(z)/(1-alpha) - mu T).
    mu and sigma are DAILY, T is in trading days."""
    z = z_value(alpha)
    s, m = sigma_daily * np.sqrt(horizon), mu_daily * horizon
    return v0 * (z * s - m), v0 * (s * NormalDist().pdf(z) / (1 - alpha) - m)


def monte_carlo_var_es(terminal_returns, v0: float, alpha: float):
    return var_es(-v0 * np.asarray(terminal_returns, float), alpha)


def sharpe_ratio(port_ret: pd.Series, rf_annual: float, ann: int = 252) -> float:
    """(annualized mean return - rf) / annualized volatility, from daily simple returns."""
    sd = port_ret.std(ddof=1)
    return float((port_ret.mean() * ann - rf_annual) / (sd * np.sqrt(ann))) if sd > 0 else float("nan")


def max_drawdown(values: pd.Series) -> float:
    """Largest peak-to-trough fall as a positive fraction."""
    return float((1 - values / values.cummax()).max())


def risk_table(port_ret: pd.Series, v0, mu_d, sigma_d, mc_terminal: dict) -> pd.DataFrame:
    """Rows for every method x confidence x horizon. mc_terminal maps horizon -> simulated returns."""
    rows = []
    for h in HORIZONS:
        for a in CONFIDENCES:
            for name, fn in (("Historical", lambda a=a, h=h: historical_var_es(port_ret, v0, a, h)),
                             ("Parametric", lambda a=a, h=h: parametric_var_es(mu_d, sigma_d, v0, a, h)),
                             ("Monte Carlo", lambda a=a, h=h: monte_carlo_var_es(mc_terminal[h], v0, a))):
                v, e = fn()
                rows.append({"Method": name, "Confidence": f"{a:.0%}", "Horizon": f"{h}-day", "VaR": v, "ES": e})
    return pd.DataFrame(rows)
