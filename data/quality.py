"""Data quality checks: gaps, outliers, stale bars, integrity."""

from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass, field


@dataclass
class QualityReport:
    """Result of data quality checks."""
    symbol: str
    timeframe: str
    total_bars: int
    issues: list[str] = field(default_factory=list)
    gaps: list[dict] = field(default_factory=list)
    outlier_bars: list[int] = field(default_factory=list)
    stale_bars: int = 0
    duplicate_bars: int = 0
    passed: bool = True

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [f"[{status}] {self.symbol} {self.timeframe}: {self.total_bars} bars"]
        for issue in self.issues:
            lines.append(f"  - {issue}")
        return "\n".join(lines)


def check_quality(df: pd.DataFrame, symbol: str = "", timeframe: str = "",
                  max_gap_multiplier: float = 5.0,
                  outlier_std: float = 5.0) -> QualityReport:
    """
    Run data quality checks on OHLCV DataFrame.

    Checks:
    1. Missing/null values
    2. OHLC integrity (high >= low, high >= open/close, etc.)
    3. Time gaps (missing bars beyond expected frequency)
    4. Price outliers (bars with returns > N std devs)
    5. Stale bars (identical OHLC = no movement, possible data error)
    6. Duplicate timestamps
    7. Volume anomalies (zero volume on high-activity times)
    """
    report = QualityReport(
        symbol=symbol, timeframe=timeframe, total_bars=len(df)
    )

    if df.empty:
        report.passed = False
        report.issues.append("Empty DataFrame")
        return report

    # 1. Null check
    nulls = df[["open", "high", "low", "close"]].isnull().sum().sum()
    if nulls > 0:
        report.issues.append(f"Found {nulls} null OHLC values")
        report.passed = False

    # 2. OHLC integrity
    bad_hl = (df["high"] < df["low"]).sum()
    bad_ho = (df["high"] < df["open"]).sum()
    bad_hc = (df["high"] < df["close"]).sum()
    bad_lo = (df["low"] > df["open"]).sum()
    bad_lc = (df["low"] > df["close"]).sum()
    integrity_issues = bad_hl + bad_ho + bad_hc + bad_lo + bad_lc
    if integrity_issues > 0:
        report.issues.append(f"OHLC integrity violations: {integrity_issues} bars")
        report.passed = False

    # 3. Time gaps
    if "timestamp" in df.columns and len(df) > 1:
        ts = pd.to_datetime(df["timestamp"])
        diffs = ts.diff().dropna()
        median_diff = diffs.median()
        if median_diff.total_seconds() > 0:
            large_gaps = diffs[diffs > median_diff * max_gap_multiplier]
            for idx in large_gaps.index:
                gap_info = {
                    "bar_index": int(idx),
                    "gap_size": str(large_gaps[idx]),
                    "expected": str(median_diff),
                }
                report.gaps.append(gap_info)
            if len(large_gaps) > 0:
                report.issues.append(f"Found {len(large_gaps)} time gaps > {max_gap_multiplier}x median interval")

    # 4. Price outliers
    returns = df["close"].pct_change().dropna()
    if len(returns) > 0:
        mean_ret = returns.mean()
        std_ret = returns.std()
        if std_ret > 0:
            outliers = returns[abs(returns - mean_ret) > outlier_std * std_ret]
            report.outlier_bars = list(outliers.index)
            if len(outliers) > 0:
                report.issues.append(f"Found {len(outliers)} price outliers (>{outlier_std} std devs)")

    # 5. Stale bars
    stale = (
        (df["open"] == df["high"]) &
        (df["high"] == df["low"]) &
        (df["low"] == df["close"])
    ).sum()
    report.stale_bars = int(stale)
    if stale > len(df) * 0.05:  # more than 5% stale
        report.issues.append(f"Found {stale} stale bars ({stale/len(df)*100:.1f}%)")

    # 6. Duplicates
    if "timestamp" in df.columns:
        dupes = df["timestamp"].duplicated().sum()
        report.duplicate_bars = int(dupes)
        if dupes > 0:
            report.issues.append(f"Found {dupes} duplicate timestamps")
            report.passed = False

    # 7. Zero volume (warning only for forex intraday)
    zero_vol = (df["volume"] == 0).sum()
    if zero_vol > len(df) * 0.3:
        report.issues.append(f"High zero-volume bars: {zero_vol} ({zero_vol/len(df)*100:.1f}%)")

    return report
