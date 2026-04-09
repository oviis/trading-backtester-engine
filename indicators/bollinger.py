"""Bollinger Bands."""

from __future__ import annotations
import pandas as pd


def bollinger_bands(series: pd.Series, length: int = 20,
                    mult: float = 2.0) -> dict[str, pd.Series]:
    """
    Bollinger Bands.

    Returns:
        {"upper": Series, "middle": Series, "lower": Series, "width": Series}
    """
    middle = series.rolling(window=length, min_periods=length).mean()
    std = series.rolling(window=length, min_periods=length).std()
    upper = middle + mult * std
    lower = middle - mult * std
    width = (upper - lower) / middle

    return {
        "upper": upper,
        "middle": middle,
        "lower": lower,
        "width": width,
    }
