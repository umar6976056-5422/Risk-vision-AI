"""Weights and portfolio statistics. Portfolio convention: constant weights (rebalanced daily)."""
import numpy as np
import pandas as pd

WEIGHT_TOL = 1e-4   # weights must sum to 1 within 0.01 percentage points


def equal_weights(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def validate_weights(w, normalize: bool = False, tol: float = WEIGHT_TOL) -> np.ndarray:
    w = np.asarray(w, float)
    if (w < 0).any():
        raise ValueError("Weights cannot be negative (long-only).")
    if w.sum() <= 0:
        raise ValueError("Weights must have a positive total.")
    if abs(w.sum() - 1) > tol:
        if normalize:
            return w / w.sum()
        raise ValueError(f"Weights sum to {100 * w.sum():.2f}%, not 100%. Fix them or tick 'normalize'.")
    return w


def cap_check(n: int, max_weight):
    """(ok, message). With cap c and n assets the weights can only sum to 1 if c * n >= 1."""
    if max_weight is None:
        return True, ""
    if max_weight * n < 1 - 1e-12:
        need = int(np.ceil(1 / max_weight))
        return False, (f"Infeasible: {n} assets x {max_weight:.0%} cap = {n * max_weight:.0%} < 100%. "
                       f"Raise the cap to at least {1 / n:.1%} or select at least {need} assets.")
    return True, ""


def stats(w, mu, cov) -> dict:
    """mu_p = w'mu; variance = w' Sigma w; volatility = sqrt(variance). Annual units."""
    w, mu, cov = np.asarray(w, float), np.asarray(mu, float), np.asarray(cov, float)
    var = float(w @ cov @ w)
    return {"return": float(w @ mu), "variance": var, "volatility": float(np.sqrt(var))}


def risk_contributions(w, cov) -> np.ndarray:
    """RC_i = w_i (Sigma w)_i / sigma_p. They add up to sigma_p exactly."""
    w, cov = np.asarray(w, float), np.asarray(cov, float)
    return w * (cov @ w) / np.sqrt(w @ cov @ w)


def daily_portfolio_returns(simple_ret: pd.DataFrame, w) -> pd.Series:
    """Constant-weight daily simple return: r_p = w' r."""
    return pd.Series(simple_ret.to_numpy() @ np.asarray(w, float), index=simple_ret.index, name="portfolio")


def value_series(port_ret: pd.Series, v0: float) -> pd.Series:
    return v0 * (1 + port_ret).cumprod()
