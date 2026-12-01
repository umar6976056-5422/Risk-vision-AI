"""Random Forest risk models. Chronological split, purge gap, thresholds fitted on training data only."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_absolute_error, mean_squared_error,
                             precision_recall_fscore_support)

CLASSES = ["Low", "Medium", "High"]
MIN_ROWS = 300


def build_features(r: pd.Series) -> pd.DataFrame:
    """Features at day t use returns up to day t only."""
    f = pd.DataFrame(index=r.index)
    for k in range(1, 6):
        f[f"lag{k}"] = r.shift(k - 1)
    f["mean5"], f["mean20"] = r.rolling(5).mean(), r.rolling(20).mean()
    f["vol5"], f["vol10"], f["vol20"] = r.rolling(5).std(), r.rolling(10).std(), r.rolling(20).std()
    wealth = (1 + r).cumprod()
    f["drawdown20"] = 1 - wealth / wealth.rolling(20).max()
    return f


def future_realized_vol(r: pd.Series, horizon: int = 10, ann: int = 252) -> pd.Series:
    """Target at day t = annualized std of returns on days t+1 .. t+horizon (future only)."""
    s = r.iloc[::-1].rolling(horizon).std().iloc[::-1]     # std of days t .. t+h-1
    return s.shift(-1) * np.sqrt(ann)


def prepare(r: pd.Series, horizon=10, ann=252, train_frac=0.7):
    X, y = build_features(r), future_realized_vol(r, horizon, ann)
    data = pd.concat([X, y.rename("target")], axis=1).dropna()
    n_train = int(len(data) * train_frac)
    train = data.iloc[:max(n_train - horizon, 0)]          # purge: last `horizon` rows' targets overlap the test period
    test = data.iloc[n_train:]
    return train, test, X


def train_models(r: pd.Series, horizon=10, ann=252, seed=42) -> dict:
    if len(r) < MIN_ROWS:
        raise ValueError(f"Only {len(r)} observations; at least {MIN_ROWS} are needed to train and test honestly.")
    train, test, X_all = prepare(r, horizon, ann)
    if len(train) < 100 or len(test) < 50:
        raise ValueError("Train/test sets are too small after the chronological split.")
    cols = [c for c in train.columns if c != "target"]
    q1, q2 = np.quantile(train["target"], [1 / 3, 2 / 3])      # thresholds from TRAINING data only
    lab = lambda s: np.digitize(s, [q1, q2])
    ytr_c, yte_c = lab(train["target"]), lab(test["target"])
    kw = dict(n_estimators=200, max_depth=6, min_samples_leaf=5, random_state=seed, n_jobs=1)
    clf = RandomForestClassifier(**kw).fit(train[cols], ytr_c)
    reg = RandomForestRegressor(**kw).fit(train[cols], train["target"])
    pc, pr = clf.predict(test[cols]), reg.predict(test[cols])
    p, rc, f1, _ = precision_recall_fscore_support(yte_c, pc, average="macro", zero_division=0)
    maj = np.bincount(ytr_c).argmax()
    persist = test["vol10"] * np.sqrt(ann)                    # baseline: "tomorrow's vol = last 10 days' vol"
    mean_base = np.full(len(test), train["target"].mean())
    rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
    last = X_all.iloc[[-1]][cols]
    return {
        "thresholds": (float(q1), float(q2)), "n_train": len(train), "n_test": len(test),
        "train_end": train.index[-1], "test_start": test.index[0], "test_end": test.index[-1],
        "classifier": {"accuracy": float(accuracy_score(yte_c, pc)), "precision": float(p), "recall": float(rc),
                       "f1": float(f1), "baseline_accuracy": float(accuracy_score(yte_c, np.full(len(yte_c), maj))),
                       "confusion": confusion_matrix(yte_c, pc, labels=[0, 1, 2])},
        "regressor": {"mae": float(mean_absolute_error(test["target"], pr)), "rmse": rmse(test["target"], pr),
                      "persistence_mae": float(mean_absolute_error(test["target"], persist)),
                      "persistence_rmse": rmse(test["target"], persist),
                      "mean_mae": float(mean_absolute_error(test["target"], mean_base)),
                      "mean_rmse": rmse(test["target"], mean_base)},
        "importance_clf": pd.Series(clf.feature_importances_, index=cols).sort_values(),
        "importance_reg": pd.Series(reg.feature_importances_, index=cols).sort_values(),
        "latest_class": CLASSES[int(clf.predict(last)[0])], "latest_vol": float(reg.predict(last)[0]),
        "test_actual": test["target"], "test_pred": pd.Series(pr, index=test.index),
    }
