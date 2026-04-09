"""Exponential Moving Average variants."""

from __future__ import annotations
import pandas as pd
import numpy as np


def sma(series: pd.Series, length: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(window=length, min_periods=length).mean()


def ema(series: pd.Series, length: int) -> pd.Series:
    """Exponential Moving Average (matches Pine Script EMA)."""
    return series.ewm(span=length, adjust=False).mean()


def dema(series: pd.Series, length: int) -> pd.Series:
    """Double EMA: 2*EMA - EMA(EMA)."""
    e1 = ema(series, length)
    e2 = ema(e1, length)
    return 2 * e1 - e2


def ema_cloud(df: pd.DataFrame, fast: int, slow: int,
              source: str = "hl2") -> dict[str, pd.Series]:
    """
    Compute EMA cloud (Ripster-style).

    Returns:
        {"fast": Series, "slow": Series, "bull": Series(bool), "width": Series}
    """
    if source == "hl2":
        src = (df["high"] + df["low"]) / 2
    elif source == "hlc3":
        src = (df["high"] + df["low"] + df["close"]) / 3
    elif source == "close":
        src = df["close"]
    else:
        src = df["close"]

    fast_ema = ema(src, fast)
    slow_ema = ema(src, slow)

    return {
        "fast": fast_ema,
        "slow": slow_ema,
        "bull": fast_ema > slow_ema,
        "width": (fast_ema - slow_ema).abs(),
    }
