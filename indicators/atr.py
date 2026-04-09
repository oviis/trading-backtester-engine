"""Average True Range and related volatility measures."""

from __future__ import annotations
import pandas as pd
import numpy as np


def true_range(df: pd.DataFrame) -> pd.Series:
    """True Range = max(H-L, |H-prevC|, |L-prevC|)."""
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Average True Range (EMA-smoothed, matches Pine)."""
    tr = true_range(df)
    return tr.ewm(span=length, adjust=False).mean()


def atr_sma(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """ATR using SMA smoothing."""
    tr = true_range(df)
    return tr.rolling(window=length, min_periods=length).mean()


def daily_range(df: pd.DataFrame) -> pd.Series:
    """Daily high-low range (for intraday bars, group by date)."""
    ts = pd.to_datetime(df["timestamp"])
    dates = ts.dt.date
    daily_highs = df.groupby(dates)["high"].transform("max")
    daily_lows = df.groupby(dates)["low"].transform("min")
    return daily_highs - daily_lows


def avg_daily_range(df: pd.DataFrame, lookback: int = 20) -> pd.Series:
    """Rolling average of daily range."""
    dr = daily_range(df)
    ts = pd.to_datetime(df["timestamp"])
    dates = ts.dt.date

    # Get unique daily ranges
    daily_dr = dr.groupby(dates).first()
    avg_dr = daily_dr.rolling(window=lookback, min_periods=1).mean()

    # Map back to each bar
    date_to_avg = avg_dr.shift(1).to_dict()  # shift to prevent lookahead
    return pd.Series(
        [date_to_avg.get(d, np.nan) for d in dates],
        index=df.index
    )


def natr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Normalized ATR (ATR as % of close)."""
    return atr(df, length) / df["close"] * 100
