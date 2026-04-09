"""
Session Volume Profile: POC, VAH, VAL, HVN, LVN detection.

Computes volume distribution across price levels within each session
to identify where institutions accumulate/distribute.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass, field


@dataclass
class VolumeProfileLevel:
    """A single price level in the volume profile."""
    price: float
    volume: float
    pct_of_total: float
    is_hvn: bool = False   # High Volume Node
    is_lvn: bool = False   # Low Volume Node


@dataclass
class SessionVolumeProfile:
    """Complete volume profile for a session."""
    session_id: int
    session_name: str
    poc: float                    # Point of Control (highest volume price)
    vah: float                    # Value Area High (70% of volume above)
    val: float                    # Value Area Low (70% of volume below)
    total_volume: float
    levels: list[VolumeProfileLevel] = field(default_factory=list)
    hvn_prices: list[float] = field(default_factory=list)  # High Volume Nodes
    lvn_prices: list[float] = field(default_factory=list)  # Low Volume Nodes


def compute_volume_profile(df: pd.DataFrame, num_levels: int = 50,
                           va_pct: float = 0.70) -> SessionVolumeProfile:
    """
    Compute volume profile for a set of bars.

    Args:
        df: OHLCV DataFrame for one session
        num_levels: number of price bins
        va_pct: value area percentage (0.70 = 70%)

    Returns:
        SessionVolumeProfile with POC, VAH, VAL, HVN/LVN
    """
    if df.empty or len(df) < 2:
        return SessionVolumeProfile(
            session_id=0, session_name="", poc=0, vah=0, val=0, total_volume=0
        )

    price_low = df["low"].min()
    price_high = df["high"].max()
    price_range = price_high - price_low

    if price_range == 0:
        return SessionVolumeProfile(
            session_id=0, session_name="",
            poc=price_low, vah=price_high, val=price_low,
            total_volume=df["volume"].sum()
        )

    # Create price bins
    bin_size = price_range / num_levels
    bins = np.linspace(price_low, price_high, num_levels + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_volumes = np.zeros(num_levels)

    # Distribute volume across bins (proportional to bar overlap)
    for _, row in df.iterrows():
        bar_low = row["low"]
        bar_high = row["high"]
        bar_vol = row["volume"]
        if bar_vol == 0:
            bar_vol = 1.0  # minimum volume for tick-based distribution

        for j in range(num_levels):
            bin_lo = bins[j]
            bin_hi = bins[j + 1]
            # Overlap between bar range and bin
            overlap_lo = max(bar_low, bin_lo)
            overlap_hi = min(bar_high, bin_hi)
            if overlap_hi > overlap_lo:
                bar_range = bar_high - bar_low
                if bar_range > 0:
                    frac = (overlap_hi - overlap_lo) / bar_range
                else:
                    frac = 1.0 / num_levels
                bin_volumes[j] += bar_vol * frac

    total_vol = bin_volumes.sum()
    if total_vol == 0:
        total_vol = 1.0

    # POC: highest volume bin
    poc_idx = np.argmax(bin_volumes)
    poc = float(bin_centers[poc_idx])

    # Value Area (expand from POC until va_pct of volume captured)
    va_target = total_vol * va_pct
    va_vol = bin_volumes[poc_idx]
    lo_idx = poc_idx
    hi_idx = poc_idx

    while va_vol < va_target and (lo_idx > 0 or hi_idx < num_levels - 1):
        expand_up = bin_volumes[hi_idx + 1] if hi_idx < num_levels - 1 else 0
        expand_down = bin_volumes[lo_idx - 1] if lo_idx > 0 else 0

        if expand_up >= expand_down and hi_idx < num_levels - 1:
            hi_idx += 1
            va_vol += bin_volumes[hi_idx]
        elif lo_idx > 0:
            lo_idx -= 1
            va_vol += bin_volumes[lo_idx]
        else:
            hi_idx += 1
            va_vol += bin_volumes[hi_idx]

    vah = float(bin_centers[hi_idx])
    val = float(bin_centers[lo_idx])

    # HVN/LVN detection (relative to mean volume)
    mean_vol = bin_volumes.mean()
    std_vol = bin_volumes.std()
    hvn_threshold = mean_vol + 0.5 * std_vol
    lvn_threshold = mean_vol - 0.5 * std_vol

    levels = []
    hvn_prices = []
    lvn_prices = []

    for j in range(num_levels):
        pct = bin_volumes[j] / total_vol
        is_hvn = bin_volumes[j] > hvn_threshold
        is_lvn = bin_volumes[j] < lvn_threshold and bin_volumes[j] > 0

        level = VolumeProfileLevel(
            price=float(bin_centers[j]),
            volume=float(bin_volumes[j]),
            pct_of_total=float(pct),
            is_hvn=is_hvn,
            is_lvn=is_lvn,
        )
        levels.append(level)

        if is_hvn:
            hvn_prices.append(float(bin_centers[j]))
        if is_lvn:
            lvn_prices.append(float(bin_centers[j]))

    sid = int(df["session_id"].iloc[0]) if "session_id" in df.columns else 0
    sname = str(df["session"].iloc[0]) if "session" in df.columns else ""

    return SessionVolumeProfile(
        session_id=sid,
        session_name=sname,
        poc=poc, vah=vah, val=val,
        total_volume=float(total_vol),
        levels=levels,
        hvn_prices=hvn_prices,
        lvn_prices=lvn_prices,
    )


def compute_session_profiles(df: pd.DataFrame, num_levels: int = 50,
                             va_pct: float = 0.70) -> dict[int, SessionVolumeProfile]:
    """
    Compute volume profile for each session in the DataFrame.

    Requires df to have 'session_id' column (from detect_sessions).

    Returns:
        Dict mapping session_id -> SessionVolumeProfile
    """
    if "session_id" not in df.columns:
        raise ValueError("DataFrame must have 'session_id' column. Run detect_sessions() first.")

    profiles = {}
    for sid, group in df.groupby("session_id"):
        if len(group) < 2:
            continue
        profile = compute_volume_profile(group, num_levels, va_pct)
        profiles[sid] = profile

    return profiles


def get_nearest_hvn(price: float, profiles: dict[int, SessionVolumeProfile],
                    max_sessions_back: int = 6) -> list[float]:
    """
    Find nearest HVN levels from recent session profiles.

    These are key institutional levels where price is likely to bounce.
    """
    all_hvns = []
    sorted_sids = sorted(profiles.keys(), reverse=True)

    for sid in sorted_sids[:max_sessions_back]:
        profile = profiles[sid]
        all_hvns.extend(profile.hvn_prices)

    # Sort by distance to current price
    all_hvns.sort(key=lambda p: abs(p - price))
    return all_hvns


def get_naked_pocs(price: float, profiles: dict[int, SessionVolumeProfile],
                   tested_threshold: float = 0.0005) -> list[float]:
    """
    Find POC levels from past sessions that haven't been retested.

    Naked POCs are strong institutional levels.
    """
    sorted_sids = sorted(profiles.keys())
    pocs = []

    for sid in sorted_sids:
        poc = profiles[sid].poc
        # Check if any later session's bars tested this POC
        tested = False
        for later_sid in sorted_sids:
            if later_sid <= sid:
                continue
            later_profile = profiles[later_sid]
            for level in later_profile.levels:
                if abs(level.price - poc) / max(poc, 0.0001) < tested_threshold:
                    tested = True
                    break
            if tested:
                break

        if not tested:
            pocs.append(poc)

    pocs.sort(key=lambda p: abs(p - price))
    return pocs
