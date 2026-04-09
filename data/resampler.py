"""Resample OHLCV data to higher timeframes + HTF forward-fill."""

from __future__ import annotations
import pandas as pd
import numpy as np

# Pandas resample rules
_RESAMPLE_RULES = {
    "5m": "5min", "15m": "15min", "30m": "30min",
    "1H": "1h", "4H": "4h", "1D": "1D", "1W": "1W",
}


def resample_ohlcv(df: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    """
    Resample OHLCV data to a higher timeframe.

    Args:
        df: DataFrame with timestamp, open, high, low, close, volume
        target_tf: target timeframe ("5m", "15m", "1H", "4H", "1D", "1W")

    Returns:
        Resampled DataFrame with same columns.
    """
    rule = _RESAMPLE_RULES.get(target_tf)
    if rule is None:
        raise ValueError(f"Unsupported resample target: {target_tf}")

    df = df.copy()
    df = df.set_index("timestamp")

    resampled = df.resample(rule).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna(subset=["open"])

    resampled = resampled.reset_index()
    return resampled


def compute_htf_indicator(base_df: pd.DataFrame, htf_df: pd.DataFrame,
                          indicator_series: pd.Series,
                          lag_bars: int = 1) -> pd.Series:
    """
    Map a HTF indicator back to the base timeframe with forward-fill.

    This emulates Pine Script's request.security() with lookahead=off:
    - HTF values are only available after the HTF bar closes
    - We apply a lag to prevent lookahead bias

    Args:
        base_df: base timeframe DataFrame (must have 'timestamp' column)
        htf_df: higher timeframe DataFrame (must have 'timestamp' column)
        indicator_series: the indicator computed on htf_df (same index as htf_df)
        lag_bars: number of HTF bars to lag (1 = no lookahead, matching Pine default)

    Returns:
        Series aligned to base_df index with forward-filled HTF values.
    """
    # Create HTF series with timestamp index
    htf_values = pd.Series(
        indicator_series.values,
        index=pd.to_datetime(htf_df["timestamp"]),
        name=indicator_series.name if hasattr(indicator_series, 'name') else "htf_ind"
    )

    # Apply lag (shift forward in time = delay availability)
    if lag_bars > 0:
        htf_values = htf_values.shift(lag_bars)

    # Reindex to base timeframe with forward-fill
    base_ts = pd.to_datetime(base_df["timestamp"])
    aligned = htf_values.reindex(
        htf_values.index.union(base_ts)
    ).ffill().reindex(base_ts)

    return aligned.values


def get_session_bars(df: pd.DataFrame, session_start_hour: int,
                     session_end_hour: int, tz: str = "US/Eastern") -> pd.DataFrame:
    """
    Extract bars belonging to a specific trading session.

    Handles wrap-around sessions (e.g., Asia: 18:00-01:00).
    """
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"])

    # Convert to EST for session detection
    if ts.dt.tz is not None:
        ts_est = ts.dt.tz_convert(tz)
    else:
        ts_est = ts.dt.tz_localize("UTC").dt.tz_convert(tz)

    hours = ts_est.dt.hour

    if session_start_hour <= session_end_hour:
        mask = (hours >= session_start_hour) & (hours < session_end_hour)
    else:
        # Wrap-around (e.g., Asia 18-01)
        mask = (hours >= session_start_hour) | (hours < session_end_hour)

    return df[mask].copy()
