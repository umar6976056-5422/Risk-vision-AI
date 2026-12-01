"""Load, detect, pivot and validate price data. Nothing is invented or filled without consent."""
import io
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
WIDE_FILE = "RiskVisionAI_Synthetic_Historical_Prices.csv"
LONG_FILE = "RiskVisionAI_Synthetic_OHLCV_Long.csv"
MAX_ASSETS = 10
MIN_OBS = 60
_CANON = {"date": "Date", "ticker": "Ticker", "close": "Close", "sector": "Sector",
          "open": "Open", "high": "High", "low": "Low", "volume": "Volume"}


def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    return df.rename(columns={c: _CANON.get(str(c).strip().lower(), str(c).strip()) for c in df.columns})


def detect_format(df: pd.DataFrame) -> str:
    """'long' if Date, Ticker and Close exist; 'wide' if there is a Date column."""
    if {"Date", "Ticker", "Close"} <= set(df.columns):
        return "long"
    if "Date" in df.columns:
        return "wide"
    raise ValueError("No 'Date' column found. Use a wide file (Date + one column per asset) "
                     "or a long file (Date, Ticker, Close).")


def _parse_dates(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, errors="coerce")
    if d.isna().any():
        raise ValueError(f"{int(d.isna().sum())} rows have unreadable dates.")
    return d


def to_panel(df: pd.DataFrame, fmt: str = "auto") -> pd.DataFrame:
    """Return a Date x Asset price table (raw: may still contain NaN)."""
    fmt = detect_format(df) if fmt == "auto" else fmt
    df = df.copy()
    df["Date"] = _parse_dates(df["Date"])
    if fmt == "long":
        if df.duplicated(["Date", "Ticker"]).any():
            raise ValueError(f"{int(df.duplicated(['Date', 'Ticker']).sum())} duplicate Date-Ticker pairs found.")
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        panel = df.pivot(index="Date", columns="Ticker", values="Close")
    else:
        if df["Date"].duplicated().any():
            raise ValueError(f"{int(df['Date'].duplicated().sum())} duplicate dates found.")
        panel = df.set_index("Date")
        for c in panel.columns:
            num = pd.to_numeric(panel[c], errors="coerce")
            if (num.isna() & panel[c].notna()).any():
                raise ValueError(f"Column '{c}' contains non-numeric values.")
            panel[c] = num
    panel.columns = [str(c) for c in panel.columns]
    return panel.sort_index()


def clean_panel(panel: pd.DataFrame, policy: str = "error", ffill_limit: int = 3, min_obs: int = MIN_OBS):
    """Validate prices. policy for missing values: 'error' | 'complete_case' | 'ffill' (limited, user consent).
    Returns (clean_panel, report dict)."""
    if panel.shape[1] == 0:
        raise ValueError("No asset columns found.")
    if np.isinf(panel.to_numpy(float)).any():
        raise ValueError("Infinite prices found.")
    if (panel.dropna(how="all") <= 0).any().any():
        raise ValueError("Prices must be strictly positive (zero or negative values found).")
    miss = panel.isna().sum()
    notes, warns = [], []
    out = panel
    if miss.sum() > 0:
        if policy == "error":
            raise ValueError(f"Missing prices found ({int(miss.sum())} cells in {int((miss > 0).sum())} assets). "
                             "Choose 'complete-case' (drop those dates) or 'limited forward fill' in Market Data.")
        if policy == "complete_case":
            out = panel.dropna()
            notes.append(f"Complete-case policy: {len(panel) - len(out)} dates with any missing price were dropped.")
        elif policy == "ffill":
            out = panel.ffill(limit=ffill_limit)
            if out.isna().any().any():
                raise ValueError(f"Some gaps are longer than {ffill_limit} days; forward fill refused. Use complete-case.")
            notes.append(f"Forward fill (max {ffill_limit} days) applied to {int(miss.sum())} missing cells with your consent.")
        else:
            raise ValueError(f"Unknown missing-value policy '{policy}'.")
    if len(out) < min_obs:
        raise ValueError(f"Only {len(out)} observations; at least {min_obs} are needed.")
    lr = np.log(out / out.shift(1)).dropna()
    flat = [c for c in lr.columns if lr[c].std() == 0]
    if flat:
        warns.append(f"Constant price series (zero volatility): {flat}. Deselect them.")
    gaps = out.index.to_series().diff().dt.days.dropna()
    if (gaps > 7).any():
        warns.append(f"{int((gaps > 7).sum())} gaps longer than 7 calendar days between observations.")
    report = {"notes": notes, "warnings": warns, "missing_counts": miss, "n_obs": len(out),
              "n_assets": out.shape[1], "start": out.index[0], "end": out.index[-1]}
    return out, report


def load_builtin(kind: str = "wide") -> pd.DataFrame:
    """Built-in synthetic panel from the supplied files (kind: 'wide' or 'long')."""
    fname = WIDE_FILE if kind == "wide" else LONG_FILE
    return to_panel(read_csv_bytes((DATA_DIR / fname).read_bytes()))


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """r_t = ln(P_t / P_(t-1))"""
    return np.log(prices / prices.shift(1)).dropna()


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """R_t = P_t / P_(t-1) - 1"""
    return (prices / prices.shift(1) - 1).dropna()
