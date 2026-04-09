"""Session detection, killzones, midnight open, session H/L tracking."""

from __future__ import annotations
import pandas as pd
import numpy as np
from backtester.config import SESSIONS, KILLZONES


def detect_sessions(df: pd.DataFrame, tz: str = "US/Eastern") -> pd.DataFrame:
    """
    Add session columns to DataFrame.

    Columns added:
        hour_est: EST hour
        session: "asia" | "london" | "ny" | "off"
        killzone: "london_kz" | "ny_kz" | None
        new_trading_day: True on first bar of NY session
        midnight_open: price at 00:00 EST
        session_id: unique ID per session instance
    """
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"])

    if ts.dt.tz is not None:
        ts_est = ts.dt.tz_convert(tz)
    else:
        ts_est = ts.dt.tz_localize("UTC").dt.tz_convert(tz)

    hours = ts_est.dt.hour
    df["hour_est"] = hours.values
    df["date_est"] = ts_est.dt.date.values

    # Session detection
    sessions = pd.Series("off", index=df.index)
    for name, times in SESSIONS.items():
        s, e = times["start"], times["end"]
        if s <= e:
            mask = (hours >= s) & (hours < e)
        else:
            mask = (hours >= s) | (hours < e)
        sessions[mask] = name
    df["session"] = sessions.values

    # Killzone detection
    killzones = pd.Series(None, index=df.index, dtype=object)
    for name, times in KILLZONES.items():
        s, e = times["start"], times["end"]
        if s <= e:
            mask = (hours >= s) & (hours < e)
        else:
            mask = (hours >= s) | (hours < e)
        killzones[mask] = name
    df["killzone"] = killzones.values

    # New trading day (first bar at or after 00:00 EST each date)
    df["new_trading_day"] = False
    prev_date = None
    for i in range(len(df)):
        d = df["date_est"].iloc[i]
        if d != prev_date:
            df.iloc[i, df.columns.get_loc("new_trading_day")] = True
            prev_date = d

    # Midnight open (price at 00:00 EST)
    midnight_open = pd.Series(np.nan, index=df.index)
    current_midnight = np.nan
    for i in range(len(df)):
        h = int(df["hour_est"].iloc[i])
        if df["new_trading_day"].iloc[i] or h == 0:
            current_midnight = df["open"].iloc[i]
        midnight_open.iloc[i] = current_midnight
    df["midnight_open"] = midnight_open.values

    # Session ID (increments on session change)
    session_id = pd.Series(0, index=df.index)
    sid = 0
    prev_session = ""
    for i in range(len(df)):
        s = df["session"].iloc[i]
        if s != prev_session:
            sid += 1
            prev_session = s
        session_id.iloc[i] = sid
    df["session_id"] = session_id.values

    return df


def session_high_low(df: pd.DataFrame) -> pd.DataFrame:
    """
    Track running session high/low.

    Adds: session_high, session_low, prev_session_high, prev_session_low
    """
    df = df.copy()
    session_high = pd.Series(np.nan, index=df.index)
    session_low = pd.Series(np.nan, index=df.index)
    prev_sh = pd.Series(np.nan, index=df.index)
    prev_sl = pd.Series(np.nan, index=df.index)

    curr_high = -np.inf
    curr_low = np.inf
    last_high = np.nan
    last_low = np.nan
    prev_sid = -1

    for i in range(len(df)):
        sid = df["session_id"].iloc[i]
        if sid != prev_sid:
            last_high = curr_high if curr_high != -np.inf else np.nan
            last_low = curr_low if curr_low != np.inf else np.nan
            curr_high = df["high"].iloc[i]
            curr_low = df["low"].iloc[i]
            prev_sid = sid
        else:
            curr_high = max(curr_high, df["high"].iloc[i])
            curr_low = min(curr_low, df["low"].iloc[i])

        session_high.iloc[i] = curr_high
        session_low.iloc[i] = curr_low
        prev_sh.iloc[i] = last_high
        prev_sl.iloc[i] = last_low

    df["session_high"] = session_high.values
    df["session_low"] = session_low.values
    df["prev_session_high"] = prev_sh.values
    df["prev_session_low"] = prev_sl.values

    return df


def midnight_sweep(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect if price swept above/below midnight open.

    Adds: swept_above_midnight, swept_below_midnight
    """
    df = df.copy()
    swept_above = pd.Series(False, index=df.index)
    swept_below = pd.Series(False, index=df.index)

    current_date = None
    above = False
    below = False

    for i in range(len(df)):
        d = df["date_est"].iloc[i]
        if d != current_date:
            current_date = d
            above = False
            below = False

        mo = df["midnight_open"].iloc[i]
        if not np.isnan(mo):
            if df["high"].iloc[i] > mo:
                above = True
            if df["low"].iloc[i] < mo:
                below = True

        swept_above.iloc[i] = above
        swept_below.iloc[i] = below

    df["swept_above_midnight"] = swept_above.values
    df["swept_below_midnight"] = swept_below.values

    return df
