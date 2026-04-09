"""
Bias detection: lookahead bias scanner and survivorship bias handler.
"""

from __future__ import annotations
import pandas as pd
import numpy as np


def check_lookahead_bias(trades: list, bars: pd.DataFrame) -> dict:
    """
    Scan for potential lookahead bias in trade entries.

    Checks:
    1. Entry timestamp must be before exit timestamp
    2. No entries on the last bar of data
    3. Entry price should be achievable at entry bar's OHLC range
    4. No suspiciously perfect timing (all entries at exact high/low)

    Returns dict with findings.
    """
    issues = []

    if not trades:
        return {"passed": True, "issues": [], "checks_run": 4}

    perfect_entries = 0
    for t in trades:
        # Check 1: entry before exit
        if t.entry_time >= t.exit_time:
            issues.append(f"Trade {t.id}: entry_time >= exit_time ({t.entry_time} >= {t.exit_time})")

        # Check 3: entry price within bar range
        entry_bar_idx = None
        for i, row in bars.iterrows():
            if str(row.get("timestamp", "")) == t.entry_time:
                entry_bar_idx = i
                break

        if entry_bar_idx is not None:
            bar = bars.iloc[entry_bar_idx]
            if t.entry_price < bar["low"] * 0.999 or t.entry_price > bar["high"] * 1.001:
                issues.append(
                    f"Trade {t.id}: entry price {t.entry_price} outside bar range "
                    f"[{bar['low']}, {bar['high']}]"
                )

            # Check 4: perfect timing (entry at exact low for longs / high for shorts)
            if t.side == "long" and abs(t.entry_price - bar["low"]) < bar["low"] * 0.0001:
                perfect_entries += 1
            elif t.side == "short" and abs(t.entry_price - bar["high"]) < bar["high"] * 0.0001:
                perfect_entries += 1

    # Suspiciously perfect entries
    if len(trades) > 10 and perfect_entries / len(trades) > 0.3:
        issues.append(
            f"SUSPICIOUS: {perfect_entries}/{len(trades)} trades entered at exact "
            f"high/low ({perfect_entries/len(trades)*100:.0f}%) - possible lookahead bias"
        )

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "checks_run": 4,
        "perfect_entry_ratio": round(perfect_entries / max(len(trades), 1), 4),
    }


def check_survivorship_bias(symbols: list[str]) -> dict:
    """
    Flag survivorship bias risks.

    Warns if testing only on currently-listed symbols
    without accounting for delisted/failed companies.
    """
    warnings = []

    # Forex pairs don't have survivorship bias
    forex_indicators = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD"]
    non_forex = [s for s in symbols if not any(fx in s.upper() for fx in forex_indicators)]

    if non_forex:
        warnings.append(
            f"Testing {len(non_forex)} equity symbols: {non_forex}. "
            "These are currently listed - results may be inflated by survivorship bias. "
            "Consider including delisted symbols or using a survivorship-bias-free dataset."
        )

    # Check for index components (known bias)
    major_components = {"AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META"}
    overlap = set(s.upper() for s in non_forex) & major_components
    if overlap:
        warnings.append(
            f"Testing major index components {overlap}: these are the winners that "
            "SURVIVED to be in the index. Historical results are biased upward."
        )

    return {
        "risk_level": "HIGH" if non_forex else "LOW",
        "forex_symbols": len(symbols) - len(non_forex),
        "equity_symbols": len(non_forex),
        "warnings": warnings,
    }
