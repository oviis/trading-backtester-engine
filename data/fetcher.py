"""Data fetching from yfinance, ccxt, CSV files, or TradingView (via CDP)."""

from __future__ import annotations
import json
import subprocess
import pandas as pd
from pathlib import Path
from backtester.config import YFINANCE_MAP

# yfinance interval mapping
_YF_INTERVALS = {
    "1m": "1m", "5m": "5m", "15m": "15m",
    "1H": "1h", "4H": "4h", "1D": "1d",
}

# yfinance max period by interval
_YF_MAX_DAYS = {
    "1m": 7, "5m": 60, "15m": 60, "1H": 730, "4H": 730, "1D": 10000,
}


def fetch_yfinance(symbol: str, timeframe: str,
                   start: str, end: str) -> pd.DataFrame:
    """
    Fetch OHLCV data from yfinance.

    Args:
        symbol: e.g. "EURUSD", "GBPJPY", "RKLB"
        timeframe: "1m", "5m", "15m", "1H", "4H", "1D"
        start: "2025-01-01"
        end: "2026-04-08"

    Returns:
        DataFrame with columns: timestamp, open, high, low, close, volume
    """
    import yfinance as yf

    yf_symbol = YFINANCE_MAP.get(symbol, symbol)
    yf_interval = _YF_INTERVALS.get(timeframe, timeframe)

    ticker = yf.Ticker(yf_symbol)
    df = ticker.history(start=start, end=end, interval=yf_interval)

    if df.empty:
        raise ValueError(f"No data returned for {yf_symbol} ({timeframe}) from {start} to {end}")

    df = df.reset_index()
    # Normalize column names
    rename_map = {}
    for col in df.columns:
        cl = col.lower()
        if cl in ("date", "datetime"):
            rename_map[col] = "timestamp"
        elif cl == "open":
            rename_map[col] = "open"
        elif cl == "high":
            rename_map[col] = "high"
        elif cl == "low":
            rename_map[col] = "low"
        elif cl == "close":
            rename_map[col] = "close"
        elif cl == "volume":
            rename_map[col] = "volume"

    df = df.rename(columns=rename_map)
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.dropna(subset=["open", "high", "low", "close"])

    return df


def fetch_ccxt(symbol: str, timeframe: str,
               start: str, end: str,
               exchange: str = "binance") -> pd.DataFrame:
    """Fetch OHLCV from a crypto exchange via ccxt."""
    import ccxt
    from datetime import datetime

    ex = getattr(ccxt, exchange)()
    tf_map = {"1m": "1m", "5m": "5m", "15m": "15m", "1H": "1h", "4H": "4h", "1D": "1d"}
    ccxt_tf = tf_map.get(timeframe, timeframe)

    since = int(datetime.fromisoformat(start).timestamp() * 1000)
    end_ts = int(datetime.fromisoformat(end).timestamp() * 1000)

    all_bars = []
    while since < end_ts:
        bars = ex.fetch_ohlcv(symbol, ccxt_tf, since=since, limit=1000)
        if not bars:
            break
        all_bars.extend(bars)
        since = bars[-1][0] + 1

    if not all_bars:
        raise ValueError(f"No data from {exchange} for {symbol} ({timeframe})")

    df = pd.DataFrame(all_bars, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df[df["timestamp"] <= end]
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df


def load_csv(path: str | Path, symbol: str = "",
             timeframe: str = "") -> pd.DataFrame:
    """
    Load OHLCV from a CSV file.

    Expected columns: timestamp/date/datetime, open, high, low, close, volume
    Flexible parsing: handles various date formats and column naming.
    """
    df = pd.read_csv(path)

    # Normalize column names to lowercase
    df.columns = [c.strip().lower() for c in df.columns]

    # Find timestamp column
    ts_col = None
    for candidate in ["timestamp", "datetime", "date", "time"]:
        if candidate in df.columns:
            ts_col = candidate
            break
    if ts_col is None:
        raise ValueError(f"No timestamp column found in {path}. Columns: {list(df.columns)}")

    df = df.rename(columns={ts_col: "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.dropna(subset=["open", "high", "low", "close"])

    return df


# TradingView resolution mapping (backtester timeframe → TV resolution)
_TV_RESOLUTIONS = {
    "1m": "1", "5m": "5", "15m": "15",
    "1H": "60", "4H": "240", "1D": "1D", "1W": "1W", "1M": "1M",
}

# Path to the TradingView bar fetcher script
_TV_FETCH_SCRIPT = Path(__file__).parent.parent.parent / "tradingview-mcp" / "scripts" / "fetch_tv_bars.js"


def fetch_tradingview(symbol: str, timeframe: str,
                      start: str, end: str) -> pd.DataFrame:
    """
    Fetch OHLCV data from TradingView Desktop via Chrome DevTools Protocol.

    Requires TradingView running with --remote-debugging-port=9222.
    Navigates the chart to the symbol/timeframe, then reads ALL loaded bars.

    Args:
        symbol: e.g. "EURUSD", "BLACKBULL:GBPJPY", "AAPL"
        timeframe: "1m", "5m", "15m", "1H", "4H", "1D"
        start: "2025-01-01"
        end: "2026-04-08"

    Returns:
        DataFrame with columns: timestamp, open, high, low, close, volume
    """
    if not _TV_FETCH_SCRIPT.exists():
        raise FileNotFoundError(
            f"TradingView fetch script not found at {_TV_FETCH_SCRIPT}. "
            "Ensure tradingview-mcp is installed alongside the backtester."
        )

    tv_tf = _TV_RESOLUTIONS.get(timeframe)
    if not tv_tf:
        raise ValueError(f"Unsupported timeframe for TradingView: {timeframe}. "
                         f"Supported: {list(_TV_RESOLUTIONS.keys())}")

    cmd = ["node", str(_TV_FETCH_SCRIPT), "--symbol", symbol, "--timeframe", tv_tf]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        raise TimeoutError(
            f"TradingView bar fetch timed out for {symbol}/{timeframe}. "
            "Is TradingView running with --remote-debugging-port=9222?"
        )

    if result.returncode != 0:
        raise RuntimeError(f"TradingView fetch failed for {symbol}/{timeframe}: {result.stderr.strip()}")

    try:
        bars = json.loads(result.stdout.strip())
    except json.JSONDecodeError:
        raise RuntimeError(f"Could not parse TradingView output for {symbol}/{timeframe}: {result.stdout[:200]}")

    if not bars:
        raise ValueError(f"No bars returned from TradingView for {symbol} ({timeframe})")

    df = pd.DataFrame(bars)
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()

    # Filter to requested date range
    start_dt = pd.Timestamp(start, tz="UTC")
    end_dt = pd.Timestamp(end, tz="UTC")
    df = df[(df["timestamp"] >= start_dt) & (df["timestamp"] <= end_dt)]

    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.dropna(subset=["open", "high", "low", "close"])

    return df


def fetch(symbol: str, timeframe: str, start: str, end: str,
          source: str = "yfinance", **kwargs) -> pd.DataFrame:
    """Universal fetch dispatcher."""
    if source == "yfinance":
        return fetch_yfinance(symbol, timeframe, start, end)
    elif source == "ccxt":
        return fetch_ccxt(symbol, timeframe, start, end, **kwargs)
    elif source == "csv":
        return load_csv(kwargs["path"], symbol, timeframe)
    elif source == "tradingview":
        return fetch_tradingview(symbol, timeframe, start, end)
    else:
        raise ValueError(f"Unknown data source: {source}. Supported: yfinance, ccxt, csv, tradingview")
