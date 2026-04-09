"""Fair Value Gap (FVG), Inverse FVG (IFVG), and Breaker detection."""

from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass


@dataclass
class FVGZone:
    """A Fair Value Gap zone."""
    bar_index: int
    high: float           # top of gap
    low: float            # bottom of gap
    mid: float            # midpoint
    is_bull: bool         # True=bullish FVG (gap up), False=bearish
    volume: float         # volume on the FVG bar
    rel_volume: float     # volume relative to 20-bar avg
    is_volumized: bool    # True if volume > 1.0x avg (institutional)
    filled: bool = False  # True once price fills the gap
    filled_bar: int = -1


def detect_fvg(df: pd.DataFrame, min_gap_atr: float = 0.1,
               vol_lookback: int = 20) -> list[FVGZone]:
    """
    Detect Fair Value Gaps (3-candle gap patterns).

    Bullish FVG: candle[i-2].high < candle[i].low (gap between bar 1 and bar 3)
    Bearish FVG: candle[i-2].low > candle[i].high

    Args:
        df: OHLCV DataFrame
        min_gap_atr: minimum gap size as fraction of ATR
        vol_lookback: lookback for relative volume calculation

    Returns:
        List of FVGZone objects
    """
    from backtester.indicators.atr import atr as compute_atr
    atr_vals = compute_atr(df, 14)

    avg_vol = df["volume"].rolling(vol_lookback, min_periods=1).mean()

    zones = []

    for i in range(2, len(df)):
        atr_val = atr_vals.iloc[i]
        if atr_val == 0 or np.isnan(atr_val):
            continue

        # Bullish FVG: bar[i-2].high < bar[i].low
        gap_bull = df["low"].iloc[i] - df["high"].iloc[i-2]
        if gap_bull > min_gap_atr * atr_val:
            vol = df["volume"].iloc[i-1]  # middle candle volume
            avg_v = avg_vol.iloc[i-1] if avg_vol.iloc[i-1] > 0 else 1.0
            rel_vol = vol / avg_v

            zones.append(FVGZone(
                bar_index=i-1,
                high=float(df["low"].iloc[i]),
                low=float(df["high"].iloc[i-2]),
                mid=float((df["low"].iloc[i] + df["high"].iloc[i-2]) / 2),
                is_bull=True,
                volume=float(vol),
                rel_volume=float(rel_vol),
                is_volumized=rel_vol > 1.0,
            ))

        # Bearish FVG: bar[i-2].low > bar[i].high
        gap_bear = df["low"].iloc[i-2] - df["high"].iloc[i]
        if gap_bear > min_gap_atr * atr_val:
            vol = df["volume"].iloc[i-1]
            avg_v = avg_vol.iloc[i-1] if avg_vol.iloc[i-1] > 0 else 1.0
            rel_vol = vol / avg_v

            zones.append(FVGZone(
                bar_index=i-1,
                high=float(df["low"].iloc[i-2]),
                low=float(df["high"].iloc[i]),
                mid=float((df["low"].iloc[i-2] + df["high"].iloc[i]) / 2),
                is_bull=False,
                volume=float(vol),
                rel_volume=float(rel_vol),
                is_volumized=rel_vol > 1.0,
            ))

    return zones


def update_fvg_fills(zones: list[FVGZone], df: pd.DataFrame) -> list[FVGZone]:
    """Mark FVGs as filled when price trades through the zone."""
    for zone in zones:
        if zone.filled:
            continue
        for i in range(zone.bar_index + 2, len(df)):
            if zone.is_bull:
                # Bullish FVG filled when price drops through gap low
                if df["low"].iloc[i] <= zone.low:
                    zone.filled = True
                    zone.filled_bar = i
                    break
            else:
                # Bearish FVG filled when price rises through gap high
                if df["high"].iloc[i] >= zone.high:
                    zone.filled = True
                    zone.filled_bar = i
                    break
    return zones


def get_active_fvgs(zones: list[FVGZone], current_bar: int,
                    max_age_bars: int = 100) -> list[FVGZone]:
    """Get unfilled FVG zones near current bar."""
    active = []
    for zone in zones:
        if zone.filled:
            continue
        if current_bar - zone.bar_index > max_age_bars:
            continue
        if zone.bar_index < current_bar:
            active.append(zone)
    return active


def detect_ifvg(zones: list[FVGZone], df: pd.DataFrame) -> list[FVGZone]:
    """
    Detect Inverse FVGs (IFVGs) / Breakers.

    An IFVG occurs when an FVG is violated (filled) and then price
    returns to retest it from the opposite side.
    """
    ifvgs = []
    for zone in zones:
        if not zone.filled or zone.filled_bar < 0:
            continue

        # Look for retest after fill
        for i in range(zone.filled_bar + 1, min(zone.filled_bar + 50, len(df))):
            if zone.is_bull:
                # Bull FVG was filled (price went below). Retest as resistance → IFVG bearish
                if df["high"].iloc[i] >= zone.low and df["close"].iloc[i] < zone.low:
                    ifvgs.append(FVGZone(
                        bar_index=i,
                        high=zone.high,
                        low=zone.low,
                        mid=zone.mid,
                        is_bull=False,  # flipped
                        volume=zone.volume,
                        rel_volume=zone.rel_volume,
                        is_volumized=zone.is_volumized,
                    ))
                    break
            else:
                # Bear FVG was filled (price went above). Retest as support → IFVG bullish
                if df["low"].iloc[i] <= zone.high and df["close"].iloc[i] > zone.high:
                    ifvgs.append(FVGZone(
                        bar_index=i,
                        high=zone.high,
                        low=zone.low,
                        mid=zone.mid,
                        is_bull=True,  # flipped
                        volume=zone.volume,
                        rel_volume=zone.rel_volume,
                        is_volumized=zone.is_volumized,
                    ))
                    break

    return ifvgs
