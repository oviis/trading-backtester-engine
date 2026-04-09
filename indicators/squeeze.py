"""TTM Squeeze indicator (Bollinger inside Keltner = energy compression)."""

from __future__ import annotations
import pandas as pd
from backtester.indicators.bollinger import bollinger_bands
from backtester.indicators.keltner import keltner_channel


def squeeze(df: pd.DataFrame, bb_length: int = 20, bb_mult: float = 2.0,
            kc_length: int = 20, kc_mult: float = 1.5,
            min_bars: int = 3) -> dict[str, pd.Series]:
    """
    TTM Squeeze detection.

    Squeeze = BB inside KC (compression).
    Fire = BB expands outside KC (breakout).

    Returns:
        {"squeeze_on": bool Series, "squeeze_bars": int Series,
         "firing": bool Series, "momentum": Series}
    """
    bb = bollinger_bands(df["close"], bb_length, bb_mult)
    kc = keltner_channel(df, kc_length, kc_mult)

    squeeze_on = (bb["upper"] < kc["upper"]) & (bb["lower"] > kc["lower"])

    # Count consecutive squeeze bars
    squeeze_bars = pd.Series(0, index=df.index)
    count = 0
    for i in range(len(squeeze_on)):
        if squeeze_on.iloc[i]:
            count += 1
        else:
            count = 0
        squeeze_bars.iloc[i] = count

    # Firing: was in squeeze, now breaking out
    firing = (~squeeze_on) & (squeeze_on.shift(1).fillna(False)) & (squeeze_bars.shift(1) >= min_bars)

    # Momentum: linear regression of close - midline
    midline = (kc["upper"] + kc["lower"]) / 2
    momentum = df["close"] - midline

    return {
        "squeeze_on": squeeze_on,
        "squeeze_bars": squeeze_bars,
        "firing": firing,
        "momentum": momentum,
    }
