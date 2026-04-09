"""Relative Strength Index."""

from __future__ import annotations
import pandas as pd
import numpy as np


def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    """RSI using Wilder's smoothing (matches Pine Script)."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.ewm(alpha=1/length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/length, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def stoch_rsi(series: pd.Series, rsi_length: int = 14,
              stoch_length: int = 14, k_smooth: int = 3,
              d_smooth: int = 3) -> dict[str, pd.Series]:
    """Stochastic RSI."""
    rsi_val = rsi(series, rsi_length)
    rsi_min = rsi_val.rolling(stoch_length).min()
    rsi_max = rsi_val.rolling(stoch_length).max()
    rsi_range = rsi_max - rsi_min
    stoch = ((rsi_val - rsi_min) / rsi_range.replace(0, np.nan)) * 100
    k = stoch.rolling(k_smooth).mean()
    d = k.rolling(d_smooth).mean()
    return {"k": k, "d": d}
