"""GBM parameters, correlation checks/repair, Cholesky, correlated GBM simulation (chunked)."""
import numpy as np
import pandas as pd
from .data import log_returns, simple_returns


def estimate_hist(prices: pd.DataFrame, ann: int = 252, shrinkage: bool = False) -> dict:
    """Historical annual GBM inputs from daily log returns.
    sigma = std(r, ddof=1) * sqrt(ann);  mu = ann * (mean(r) + 0.5 * var(r))  (= ann*mean + 0.5 sigma^2).
    shrinkage=True uses Ledoit-Wolf covariance (scikit-learn) instead of the sample covariance."""
    lr = log_returns(prices)
    if shrinkage:
        from sklearn.covariance import LedoitWolf
        cov_d = pd.DataFrame(LedoitWolf().fit(lr.to_numpy()).covariance_, index=lr.columns, columns=lr.columns)
    else:
        cov_d = lr.cov()
    sig_d = np.sqrt(np.diag(cov_d))
    sigma = pd.Series(sig_d * np.sqrt(ann), index=lr.columns)
    mu = ann * lr.mean() + 0.5 * sigma**2
    corr = pd.DataFrame(cov_d.to_numpy() / np.outer(sig_d, sig_d), index=lr.columns, columns=lr.columns)
    return {"mu": mu, "sigma": sigma, "corr": corr, "cov_annual": cov_d * ann,
            "avg_simple_return_annual": simple_returns(prices).mean() * ann,
            "n_obs": len(lr), "method": "Ledoit-Wolf shrinkage" if shrinkage else "Sample covariance"}


def symmetrize_corr(M) -> np.ndarray:
    """Use the upper triangle of an edited matrix, mirror it, set the diagonal to 1."""
    M = np.asarray(M, float)
    U = np.triu(M, 1)
    return U + U.T + np.eye(len(M))


def check_corr(C) -> dict:
    C = np.asarray(C, float)
    eig = np.linalg.eigvalsh((C + C.T) / 2)
    return {"symmetric": bool(np.allclose(C, C.T, atol=1e-10)),
            "unit_diagonal": bool(np.allclose(np.diag(C), 1, atol=1e-10)),
            "in_range": bool((np.abs(C) <= 1 + 1e-12).all()),
            "min_eigenvalue": float(eig.min()), "positive_definite": bool(eig.min() > 1e-10)}


def repair_corr(C, eps: float = 1e-8):
    """Eigenvalue clipping to the nearest valid correlation matrix. Returns (C_fixed, max_abs_change)."""
    C = np.asarray(C, float)
    w, V = np.linalg.eigh((C + C.T) / 2)
    A = (V * np.clip(w, eps, None)) @ V.T
    d = np.sqrt(np.diag(A))
    F = A / np.outer(d, d)
    F = (F + F.T) / 2
    return F, float(np.abs(F - C).max())


def safe_cholesky(C):
    """Cholesky L (C = L L^T). If C is not positive definite, repair it and REPORT the change."""
    C = np.asarray(C, float)
    info = {"adjusted": False, "max_change": 0.0, "min_eigenvalue": float(np.linalg.eigvalsh((C + C.T) / 2).min())}
    try:
        return np.linalg.cholesky(C), info
    except np.linalg.LinAlgError:
        F, ch = repair_corr(C)
        info.update(adjusted=True, max_change=ch)
        return np.linalg.cholesky(F), info


def build_scenario(hist: dict, drift_mode="Historical", vol_mode="Historical", manual=None, corr_override=None) -> dict:
    """Pick drift and volatility (Historical or Manual). manual: DataFrame with columns mu, sigma."""
    mu = hist["mu"].copy()
    sigma = hist["sigma"].copy()
    if drift_mode == "Manual" or vol_mode == "Manual":
        if manual is None:
            raise ValueError("Manual mode needs manual values.")
        if drift_mode == "Manual":
            mu = manual["mu"].astype(float).reindex(mu.index)
        if vol_mode == "Manual":
            sigma = manual["sigma"].astype(float).reindex(sigma.index)
    if sigma.isna().any() or (sigma <= 0).any() or mu.isna().any():
        raise ValueError("Volatilities must be positive and all values must be filled.")
    corr = hist["corr"].to_numpy() if corr_override is None else np.asarray(corr_override, float)
    cov = np.outer(sigma, sigma) * corr
    return {"mu": mu, "sigma": sigma, "corr": corr, "cov": cov, "assets": list(mu.index)}


def _log_steps(mu, sigma, corr, horizon, n_paths, seed, ann, chunk=1000):
    """Yield (start, log-step array (m, horizon, d)) for the exact GBM update:
    log(S_{t+dt}/S_t) = (mu - 0.5 sigma^2) dt + sigma sqrt(dt) * (L z)."""
    L, info = safe_cholesky(corr)
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    dt = 1.0 / ann
    drift, vol = (mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt)
    rng = np.random.default_rng(seed)
    for s in range(0, n_paths, chunk):
        m = min(chunk, n_paths - s)
        z = rng.standard_normal((m, horizon, len(mu)))
        yield s, drift + vol * (z @ L.T), info


def simulate_gbm(s0, mu, sigma, corr, horizon, n_paths, seed, ann=252, n_store=1000):
    """Correlated GBM prices. Returns (terminal prices (n, d), stored paths (k, horizon+1, d), cholesky info)."""
    s0 = np.asarray(s0, float)
    terms, stored = [], []
    for s, steps, info in _log_steps(mu, sigma, corr, horizon, n_paths, seed, ann):
        lp = np.cumsum(steps, axis=1)
        terms.append(s0 * np.exp(lp[:, -1, :]))
        if s < n_store:
            k = min(len(steps), n_store - s)
            stored.append(s0 * np.exp(np.concatenate([np.zeros((k, 1, len(s0))), lp[:k]], axis=1)))
    return np.vstack(terms), np.vstack(stored), info


def simulate_portfolio(weights, mu, sigma, corr, horizon, n_paths, seed, ann=252, n_store=1000):
    """Constant-weight (rebalanced daily) portfolio. Daily gross return = sum_i w_i * exp(step_i);
    value path = cumulative product. Returns (terminal returns (n,), stored growth paths (k, horizon+1), info)."""
    w = np.asarray(weights, float)
    terms, stored = [], []
    for s, steps, info in _log_steps(mu, sigma, corr, horizon, n_paths, seed, ann):
        growth = np.cumprod(np.exp(steps) @ w, axis=1)          # (m, horizon)
        terms.append(growth[:, -1] - 1.0)
        if s < n_store:
            k = min(len(steps), n_store - s)
            stored.append(np.hstack([np.ones((k, 1)), growth[:k]]))
    return np.concatenate(terms), np.vstack(stored), info


def brownian_motion(n_steps=252, T=1.0, n_paths=5, seed=1):
    """W_0 = 0, increments ~ Normal(0, dt), cumulative sum."""
    dt = T / n_steps
    dW = np.random.default_rng(seed).normal(0, np.sqrt(dt), (n_paths, n_steps))
    return np.linspace(0, T, n_steps + 1), np.hstack([np.zeros((n_paths, 1)), np.cumsum(dW, axis=1)])


def correlated_brownian(rho, n_steps=252, T=1.0, seed=1):
    """Two correlated Brownian motions: dW = L dZ with L = cholesky([[1, rho], [rho, 1]])."""
    L, _ = safe_cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    dt = T / n_steps
    dW = (np.random.default_rng(seed).normal(0, np.sqrt(dt), (n_steps, 2))) @ L.T
    W = np.vstack([np.zeros((1, 2)), np.cumsum(dW, axis=0)])
    return np.linspace(0, T, n_steps + 1), W
