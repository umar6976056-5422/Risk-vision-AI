"""Rolling 1-day VaR backtest (out-of-sample) and Kupiec unconditional coverage test."""
import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2
from .risk import z_value


def rolling_var_backtest(port_ret: pd.Series, alpha: float, window: int = 250, method: str = "Historical") -> pd.DataFrame:
    """For each day t, estimate VaR from the previous `window` returns ONLY (days t-window .. t-1),
    then compare with the realized loss on day t. Exception = realized loss > VaR."""
    r = port_ret.to_numpy()
    if len(r) <= window + 20:
        raise ValueError(f"Need more than {window + 20} observations for a backtest (have {len(r)}).")
    rows = []
    for t in range(window, len(r)):
        past = r[t - window:t]
        if method == "Historical":
            var = float(np.quantile(-past, alpha, method="linear"))
        else:  # Parametric (normal): z * sigma - mu
            var = float(z_value(alpha) * past.std(ddof=1) - past.mean())
        loss = -r[t]
        rows.append((port_ret.index[t], var, loss, loss > var))
    return pd.DataFrame(rows, columns=["Date", "VaR", "Loss", "Exception"]).set_index("Date")


def kupiec_test(n_exceptions: int, n_obs: int, alpha: float) -> dict:
    """Kupiec POF test: H0 exception probability = 1 - alpha. LR ~ chi-square(1) if H0 true."""
    p, x, n = 1 - alpha, int(n_exceptions), int(n_obs)
    ll0 = xlogy(n - x, 1 - p) + xlogy(x, p)
    ll1 = xlogy(n - x, 1 - x / n) + xlogy(x, x / n)
    lr = float(max(-2 * (ll0 - ll1), 0.0))
    warns = []
    if n * p < 5:
        warns.append(f"Expected exceptions are only {n * p:.1f}; the test has very low power. Do not over-interpret.")
    return {"LR": lr, "p_value": float(chi2.sf(lr, 1)), "expected": n * p, "observed": x,
            "rate": x / n, "expected_rate": p, "warnings": warns}
