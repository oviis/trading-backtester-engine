"""MACD indicator."""

from __future__ import annotations
import pandas as pd
from backtester.indicators.ema import ema


def macd(series: pd.Series, fast: int = 12, slow: int = 26,
         signal: int = 9) -> dict[str, pd.Series]:
    """
    MACD line, signal, histogram.

    Returns:
        {"macd": Series, "signal": Series, "histogram": Series}
    """
    fast_ema = ema(series, fast)
    slow_ema = ema(series, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line

    return {
        "macd": macd_line,
        "signal": signal_line,
        "histogram": histogram,
    }
