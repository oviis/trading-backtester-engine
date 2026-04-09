"""Session VWAP with standard deviation bands."""

from __future__ import annotations
import pandas as pd
import numpy as np


def vwap(df: pd.DataFrame, session_col: str = "session_id") -> dict[str, pd.Series]:
    """
    Session VWAP with +/- 1, 2 standard deviation bands.

    Resets at each new session.

    Returns:
        {"vwap": Series, "upper1": Series, "lower1": Series,
         "upper2": Series, "lower2": Series}
    """
    vwap_vals = pd.Series(np.nan, index=df.index)
    upper1 = pd.Series(np.nan, index=df.index)
    lower1 = pd.Series(np.nan, index=df.index)
    upper2 = pd.Series(np.nan, index=df.index)
    lower2 = pd.Series(np.nan, index=df.index)

    if session_col not in df.columns:
        # Fall back to daily VWAP
        typical = (df["high"] + df["low"] + df["close"]) / 3
        cum_vol = df["volume"].cumsum()
        cum_tp_vol = (typical * df["volume"]).cumsum()
        vwap_v = cum_tp_vol / cum_vol.replace(0, np.nan)
        return {"vwap": vwap_v, "upper1": vwap_v, "lower1": vwap_v,
                "upper2": vwap_v, "lower2": vwap_v}

    for sid, group in df.groupby(session_col):
        idx = group.index
        typical = (group["high"] + group["low"] + group["close"]) / 3
        vol = group["volume"].replace(0, 1)  # avoid div by zero

        cum_vol = vol.cumsum()
        cum_tp_vol = (typical * vol).cumsum()
        session_vwap = cum_tp_vol / cum_vol

        # Running variance for bands
        cum_tp2_vol = (typical**2 * vol).cumsum()
        variance = cum_tp2_vol / cum_vol - session_vwap**2
        std_dev = np.sqrt(variance.clip(lower=0))

        vwap_vals.loc[idx] = session_vwap.values
        upper1.loc[idx] = (session_vwap + std_dev).values
        lower1.loc[idx] = (session_vwap - std_dev).values
        upper2.loc[idx] = (session_vwap + 2 * std_dev).values
        lower2.loc[idx] = (session_vwap - 2 * std_dev).values

    return {
        "vwap": vwap_vals,
        "upper1": upper1, "lower1": lower1,
        "upper2": upper2, "lower2": lower2,
    }
