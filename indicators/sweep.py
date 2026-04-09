"""Liquidity sweep detection at session highs/lows and key levels."""

from __future__ import annotations
import pandas as pd
import numpy as np


def detect_sweeps(df: pd.DataFrame, lookback: int = 3,
                  min_wick_atr: float = 0.3) -> pd.DataFrame:
    """
    Detect liquidity sweeps at session highs/lows.

    A sweep occurs when price:
    1. Exceeds a key level (session H/L, prev session H/L)
    2. Then reverses (closes back inside)
    3. Has significant wick beyond the level

    Requires df to have: session_high, session_low, prev_session_high, prev_session_low
    (from session_high_low())

    Adds columns:
        sweep_high: True when session high is swept and price reverses
        sweep_low: True when session low is swept and price reverses
        sweep_prev_high: True when prev session high is swept
        sweep_prev_low: True when prev session low is swept
        sweep_type: "buyside" | "sellside" | None
    """
    df = df.copy()

    # Need ATR for wick threshold
    from backtester.indicators.atr import atr as compute_atr
    atr_vals = compute_atr(df, 14)

    sweep_high = pd.Series(False, index=df.index)
    sweep_low = pd.Series(False, index=df.index)
    sweep_prev_high = pd.Series(False, index=df.index)
    sweep_prev_low = pd.Series(False, index=df.index)

    for i in range(lookback, len(df)):
        atr_val = atr_vals.iloc[i]
        if atr_val == 0 or np.isnan(atr_val):
            continue

        high = df["high"].iloc[i]
        low = df["low"].iloc[i]
        close = df["close"].iloc[i]
        open_price = df["open"].iloc[i]

        # Check sweep of previous session high (buyside liquidity)
        if "prev_session_high" in df.columns:
            prev_high = df["prev_session_high"].iloc[i]
            if not np.isnan(prev_high) and high > prev_high:
                wick_above = high - max(open_price, close)
                if close < prev_high and wick_above > min_wick_atr * atr_val:
                    sweep_prev_high.iloc[i] = True

        # Check sweep of previous session low (sellside liquidity)
        if "prev_session_low" in df.columns:
            prev_low = df["prev_session_low"].iloc[i]
            if not np.isnan(prev_low) and low < prev_low:
                wick_below = min(open_price, close) - low
                if close > prev_low and wick_below > min_wick_atr * atr_val:
                    sweep_prev_low.iloc[i] = True

        # Check sweep of current session extremes
        if "session_high" in df.columns:
            # Look back to see if we just made a new session high and reversed
            recent_high = df["high"].iloc[max(0, i-lookback):i].max()
            if high > recent_high:
                wick_above = high - max(open_price, close)
                if close < recent_high and wick_above > min_wick_atr * atr_val:
                    sweep_high.iloc[i] = True

        if "session_low" in df.columns:
            recent_low = df["low"].iloc[max(0, i-lookback):i].min()
            if low < recent_low:
                wick_below = min(open_price, close) - low
                if close > recent_low and wick_below > min_wick_atr * atr_val:
                    sweep_low.iloc[i] = True

    df["sweep_high"] = sweep_high.values
    df["sweep_low"] = sweep_low.values
    df["sweep_prev_high"] = sweep_prev_high.values
    df["sweep_prev_low"] = sweep_prev_low.values

    # Classify sweep type
    sweep_type = pd.Series(None, index=df.index, dtype=object)
    sweep_type[sweep_high | sweep_prev_high] = "buyside"
    sweep_type[sweep_low | sweep_prev_low] = "sellside"
    df["sweep_type"] = sweep_type.values

    return df


def detect_level_sweep(df: pd.DataFrame, level: float,
                       tolerance_atr: float = 0.1) -> pd.Series:
    """
    Detect sweep of a specific price level (e.g., POC, HVN).

    Returns bool Series: True on bars that sweep and reject the level.
    """
    from backtester.indicators.atr import atr as compute_atr
    atr_vals = compute_atr(df, 14)

    swept = pd.Series(False, index=df.index)

    for i in range(1, len(df)):
        atr_val = atr_vals.iloc[i]
        if atr_val == 0 or np.isnan(atr_val):
            continue

        tol = tolerance_atr * atr_val
        high = df["high"].iloc[i]
        low = df["low"].iloc[i]
        close = df["close"].iloc[i]

        # Sweep above level and reject
        if high > level + tol and close < level:
            swept.iloc[i] = True
        # Sweep below level and reject
        elif low < level - tol and close > level:
            swept.iloc[i] = True

    return swept
