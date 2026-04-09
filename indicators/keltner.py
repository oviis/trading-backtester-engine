"""Keltner Channel."""

from __future__ import annotations
import pandas as pd
from backtester.indicators.ema import ema
from backtester.indicators.atr import atr as compute_atr


def keltner_channel(df: pd.DataFrame, length: int = 20,
                    mult: float = 1.5, atr_length: int = 10) -> dict[str, pd.Series]:
    """
    Keltner Channel = EMA +/- mult * ATR.

    Returns:
        {"upper": Series, "middle": Series, "lower": Series}
    """
    middle = ema(df["close"], length)
    atr_val = compute_atr(df, atr_length)
    upper = middle + mult * atr_val
    lower = middle - mult * atr_val

    return {
        "upper": upper,
        "middle": middle,
        "lower": lower,
    }
