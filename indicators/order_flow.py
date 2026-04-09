"""
Order flow indicators: delta proxy, CVD, absorption, imbalance detection,
divergence analysis.

Since we don't have tick-level bid/ask data, we use volume-based proxies
that approximate institutional footprint behavior.
"""

from __future__ import annotations
import pandas as pd
import numpy as np


def delta_proxy(df: pd.DataFrame) -> pd.Series:
    """
    Candle delta proxy: volume * direction.

    Bullish candle: +volume (buyers won)
    Bearish candle: -volume (sellers won)
    Doji: proportional to close position in range
    """
    direction = pd.Series(0.0, index=df.index)
    bar_range = df["high"] - df["low"]

    # For bars with range > 0: use close position in range
    has_range = bar_range > 0
    close_position = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)
    # Scale from -1 to +1
    direction[has_range] = (2 * close_position[has_range] - 1)

    return direction * df["volume"]


def cumulative_delta(df: pd.DataFrame, lookback: int = 20) -> dict[str, pd.Series]:
    """
    Cumulative Volume Delta (CVD) proxy.

    Returns:
        {"delta": per-bar delta, "cvd": cumulative delta,
         "cvd_sma": smoothed CVD, "cvd_slope": CVD direction}
    """
    delta = delta_proxy(df)
    cvd = delta.cumsum()
    cvd_sma = cvd.rolling(lookback, min_periods=1).mean()

    # CVD slope (rising/falling over N bars)
    cvd_slope = cvd - cvd.shift(lookback // 2)

    return {
        "delta": delta,
        "cvd": cvd,
        "cvd_sma": cvd_sma,
        "cvd_slope": cvd_slope,
    }


def absorption(df: pd.DataFrame, atr_series: pd.Series = None,
               vol_lookback: int = 20,
               body_threshold: float = 0.25,
               vol_threshold: float = 1.5) -> dict[str, pd.Series]:
    """
    Absorption detection: high volume + tiny body.

    When institutions absorb selling/buying pressure, the candle shows
    high volume but doesn't move (body is small relative to range).

    Returns:
        {"absorption": bool Series,
         "absorption_bull": bool (buying absorption at lows),
         "absorption_bear": bool (selling absorption at highs)}
    """
    body = (df["close"] - df["open"]).abs()
    bar_range = df["high"] - df["low"]
    body_ratio = body / bar_range.replace(0, np.nan)

    avg_vol = df["volume"].rolling(vol_lookback, min_periods=1).mean()
    rel_vol = df["volume"] / avg_vol.replace(0, np.nan)

    # Absorption: high volume + tiny body
    is_absorption = (body_ratio < body_threshold) & (rel_vol > vol_threshold)

    # Directional: where in the range is the close?
    close_position = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)

    # Bullish absorption: absorption at a low (close in upper half)
    bull_absorption = is_absorption & (close_position > 0.5)
    # Bearish absorption: absorption at a high (close in lower half)
    bear_absorption = is_absorption & (close_position < 0.5)

    return {
        "absorption": is_absorption,
        "absorption_bull": bull_absorption,
        "absorption_bear": bear_absorption,
        "body_ratio": body_ratio,
        "rel_volume": rel_vol,
    }


def imbalance_detection(df: pd.DataFrame, lookback: int = 3,
                        ratio_threshold: float = 3.0) -> dict[str, pd.Series]:
    """
    Stacked imbalance proxy detection.

    Approximates footprint chart imbalances using consecutive
    same-direction candles with increasing volume.

    A real imbalance = 3+ consecutive price levels where buy volume >> sell volume
    (or vice versa). We proxy this with consecutive candles.

    Returns:
        {"bull_imbalance": bool Series, "bear_imbalance": bool Series,
         "imbalance_strength": float Series (0-1)}
    """
    delta = delta_proxy(df)
    is_bull = df["close"] > df["open"]
    is_bear = df["close"] < df["open"]

    # Count consecutive same-direction bars
    bull_count = pd.Series(0, index=df.index)
    bear_count = pd.Series(0, index=df.index)

    b_count = 0
    s_count = 0
    for i in range(len(df)):
        if is_bull.iloc[i]:
            b_count += 1
            s_count = 0
        elif is_bear.iloc[i]:
            s_count += 1
            b_count = 0
        else:
            b_count = 0
            s_count = 0
        bull_count.iloc[i] = b_count
        bear_count.iloc[i] = s_count

    # Volume ratio (current vs opposite direction average)
    avg_vol = df["volume"].rolling(lookback * 3, min_periods=1).mean()
    vol_ratio = df["volume"] / avg_vol.replace(0, np.nan)

    bull_imbalance = (bull_count >= lookback) & (vol_ratio > ratio_threshold / lookback)
    bear_imbalance = (bear_count >= lookback) & (vol_ratio > ratio_threshold / lookback)

    # Strength: normalize count and volume ratio
    max_count = max(bull_count.max(), bear_count.max(), 1)
    count_norm = pd.concat([bull_count, bear_count], axis=1).max(axis=1) / max_count
    vol_norm = (vol_ratio / vol_ratio.quantile(0.95)).clip(upper=1.0)
    strength = (count_norm * 0.5 + vol_norm * 0.5).clip(0, 1)

    return {
        "bull_imbalance": bull_imbalance,
        "bear_imbalance": bear_imbalance,
        "imbalance_strength": strength,
    }


def order_flow_divergence(df: pd.DataFrame, price_lookback: int = 10,
                          cvd_lookback: int = 10) -> dict[str, pd.Series]:
    """
    Detect divergence between price and order flow (CVD).

    Bull divergence: price makes lower low but CVD makes higher low
    (hidden buying, institutions accumulating)

    Bear divergence: price makes higher high but CVD makes lower high
    (hidden selling, institutions distributing)

    Returns:
        {"bull_divergence": bool Series, "bear_divergence": bool Series}
    """
    cvd_data = cumulative_delta(df, cvd_lookback)
    cvd = cvd_data["cvd"]

    # Rolling min/max for price and CVD
    price_low = df["low"].rolling(price_lookback, min_periods=1).min()
    price_high = df["high"].rolling(price_lookback, min_periods=1).max()
    cvd_low = cvd.rolling(cvd_lookback, min_periods=1).min()
    cvd_high = cvd.rolling(cvd_lookback, min_periods=1).max()

    # Current vs previous window
    prev_price_low = price_low.shift(price_lookback)
    prev_price_high = price_high.shift(price_lookback)
    prev_cvd_low = cvd_low.shift(cvd_lookback)
    prev_cvd_high = cvd_high.shift(cvd_lookback)

    # Bull divergence: lower low in price, higher low in CVD
    bull_div = (
        (df["low"] < prev_price_low) &
        (cvd > prev_cvd_low) &
        prev_price_low.notna() &
        prev_cvd_low.notna()
    )

    # Bear divergence: higher high in price, lower high in CVD
    bear_div = (
        (df["high"] > prev_price_high) &
        (cvd < prev_cvd_high) &
        prev_price_high.notna() &
        prev_cvd_high.notna()
    )

    return {
        "bull_divergence": bull_div,
        "bear_divergence": bear_div,
    }
