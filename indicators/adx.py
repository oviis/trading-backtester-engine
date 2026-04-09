"""ADX / DMI indicator."""

from __future__ import annotations
import pandas as pd
import numpy as np


def adx(df: pd.DataFrame, length: int = 14) -> dict[str, pd.Series]:
    """
    Average Directional Index with +DI and -DI.

    Returns:
        {"adx": Series, "plus_di": Series, "minus_di": Series}
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Directional Movement
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
                        index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
                         index=df.index)

    # True Range
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    # Smooth with Wilder's (RMA)
    atr_smooth = tr.ewm(alpha=1/length, adjust=False).mean()
    plus_dm_smooth = plus_dm.ewm(alpha=1/length, adjust=False).mean()
    minus_dm_smooth = minus_dm.ewm(alpha=1/length, adjust=False).mean()

    # DI values
    plus_di = 100 * plus_dm_smooth / atr_smooth
    minus_di = 100 * minus_dm_smooth / atr_smooth

    # DX and ADX
    di_sum = plus_di + minus_di
    di_sum = di_sum.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / di_sum
    adx_val = dx.ewm(alpha=1/length, adjust=False).mean()

    return {
        "adx": adx_val,
        "plus_di": plus_di,
        "minus_di": minus_di,
    }
