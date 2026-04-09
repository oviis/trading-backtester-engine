"""Higher timeframe bias indicators: weekly/daily OHLC, DRT levels, EMA."""

from __future__ import annotations
import pandas as pd
import numpy as np
from backtester.indicators.ema import ema
from backtester.data.resampler import resample_ohlcv, compute_htf_indicator


def htf_bias(df: pd.DataFrame, htf: str = "1D") -> dict[str, pd.Series]:
    """
    Compute HTF bias using daily/weekly OHLC.

    DRT (Dealing Range Theory) levels:
    - DRH = HTF High (0 level)
    - 75 DRT = DRH - 0.25 * range (premium zone)
    - 50 DRT = DRH - 0.50 * range (equilibrium)
    - 25 DRT = DRH - 0.75 * range (discount zone)
    - DRL = HTF Low (1.0 level)

    Returns dict with HTF columns mapped to base timeframe.
    """
    htf_df = resample_ohlcv(df, htf)

    if htf_df.empty:
        empty = pd.Series(np.nan, index=df.index)
        return {"htf_open": empty, "htf_high": empty, "htf_low": empty,
                "htf_close": empty, "htf_50eq": empty, "htf_25drt": empty,
                "htf_75drt": empty, "htf_bias": empty}

    htf_range = htf_df["high"] - htf_df["low"]
    htf_50eq = htf_df["low"] + htf_range * 0.5
    htf_25drt = htf_df["low"] + htf_range * 0.25
    htf_75drt = htf_df["low"] + htf_range * 0.75

    # EMA for trend
    htf_ema50 = ema(htf_df["close"], 50)

    # Bias: close vs 50 equilibrium
    htf_bias_series = pd.Series("neutral", index=htf_df.index)
    htf_bias_series[htf_df["close"] > htf_50eq] = "bullish"
    htf_bias_series[htf_df["close"] < htf_50eq] = "bearish"

    # Map back to base timeframe
    result = {}
    for name, series in [
        ("htf_open", htf_df["open"]), ("htf_high", htf_df["high"]),
        ("htf_low", htf_df["low"]), ("htf_close", htf_df["close"]),
        ("htf_50eq", htf_50eq), ("htf_25drt", htf_25drt),
        ("htf_75drt", htf_75drt), ("htf_ema50", htf_ema50),
    ]:
        result[name] = compute_htf_indicator(df, htf_df, series, lag_bars=1)

    # Bias as numeric: 1=bull, -1=bear, 0=neutral
    bias_numeric = pd.Series(0, index=htf_df.index)
    bias_numeric[htf_bias_series == "bullish"] = 1
    bias_numeric[htf_bias_series == "bearish"] = -1
    result["htf_bias"] = compute_htf_indicator(df, htf_df, bias_numeric, lag_bars=1)

    return result


def multi_tf_bias(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Compute bias across weekly + daily timeframes.

    Returns combined bias: both must agree for strong signal.
    """
    daily = htf_bias(df, "1D")
    weekly = htf_bias(df, "1W")

    # Combined: +2 = both bullish, -2 = both bearish, else mixed
    combined = daily["htf_bias"] + weekly["htf_bias"]

    return {
        "daily_bias": daily["htf_bias"],
        "weekly_bias": weekly["htf_bias"],
        "combined_bias": combined,
        "daily_50eq": daily["htf_50eq"],
        "weekly_50eq": weekly["htf_50eq"],
        "daily_25drt": daily["htf_25drt"],
        "daily_75drt": daily["htf_75drt"],
        "daily_ema50": daily["htf_ema50"],
    }
