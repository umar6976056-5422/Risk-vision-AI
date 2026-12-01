"""Long-only minimum-variance optimization and efficient frontier (scipy SLSQP / linprog)."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, linprog
from .portfolio import cap_check


def _bounds(n, max_weight):
    return [(0.0, 1.0 if max_weight is None else float(max_weight))] * n


def _verify(w, max_weight, tol=1e-6):
    ub = 1.0 if max_weight is None else max_weight
    return abs(w.sum() - 1) < tol and (w >= -tol).all() and (w <= ub + tol).all()


def min_variance(cov, max_weight=0.20) -> dict:
    """minimize w' Sigma w  s.t.  sum w = 1,  0 <= w_i <= max_weight. Never reports a failure as success."""
    cov = np.asarray(cov, float)
    n = len(cov)
    ok, msg = cap_check(n, max_weight)
    if not ok:
        return {"success": False, "weights": None, "message": msg}
    x0 = np.full(n, 1.0 / n)
    res = minimize(lambda w: w @ cov @ w, x0, jac=lambda w: 2 * cov @ w, method="SLSQP",
                   bounds=_bounds(n, max_weight), constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                                                                 "jac": lambda w: np.ones(n)}],
                   options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    if not res.success or not _verify(res.x, max_weight):
        return {"success": False, "weights": None, "message": f"Optimizer failed: {res.message}"}
    return {"success": True, "weights": w / w.sum(), "message": "Optimal solution found and constraints verified."}


def efficient_frontier(mu, cov, max_weight=0.20, n_points=30) -> pd.DataFrame:
    """Frontier from the minimum-variance portfolio up to the highest feasible return.
    Columns: volatility, return (annual). Failed points are skipped."""
    mu, cov = np.asarray(mu, float), np.asarray(cov, float)
    n = len(mu)
    mv = min_variance(cov, max_weight)
    if not mv["success"]:
        raise ValueError(mv["message"])
    lo = float(mv["weights"] @ mu)
    lp = linprog(-mu, A_eq=np.ones((1, n)), b_eq=[1], bounds=_bounds(n, max_weight), method="highs")
    if not lp.success:
        raise ValueError("Could not find the highest feasible return.")
    hi = float(mu @ lp.x)
    rows = []
    for t in np.linspace(lo, max(hi, lo), n_points):
        res = minimize(lambda w: w @ cov @ w, mv["weights"], jac=lambda w: 2 * cov @ w, method="SLSQP",
                       bounds=_bounds(n, max_weight),
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1},
                                    {"type": "eq", "fun": lambda w, t=t: w @ mu - t}],
                       options={"maxiter": 500, "ftol": 1e-12})
        if res.success and _verify(res.x, max_weight, 1e-5) and abs(res.x @ mu - t) < 1e-5:
            rows.append({"volatility": float(np.sqrt(res.x @ cov @ res.x)), "return": float(res.x @ mu)})
    return pd.DataFrame(rows)
