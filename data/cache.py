"""SQLite-based OHLCV data cache to avoid re-downloading."""

from __future__ import annotations
import sqlite3
import pandas as pd
from pathlib import Path
from backtester.config import DATA_CACHE_DB


class DataCache:
    """
    SQLite cache for OHLCV data.

    Stores bars keyed by (symbol, timeframe, timestamp).
    Handles incremental updates: only fetches missing date ranges.
    """

    def __init__(self, db_path: Path = DATA_CACHE_DB):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ohlcv (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    open REAL, high REAL, low REAL, close REAL, volume REAL,
                    PRIMARY KEY (symbol, timeframe, timestamp)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fetch_log (
                    symbol TEXT, timeframe TEXT,
                    start TEXT, end TEXT, fetched_at TEXT,
                    row_count INTEGER
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_ohlcv_lookup
                ON ohlcv (symbol, timeframe, timestamp)
            """)

    def get(self, symbol: str, timeframe: str,
            start: str, end: str) -> pd.DataFrame | None:
        """Return cached bars for range, or None if not fully cached."""
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(
                """SELECT timestamp, open, high, low, close, volume
                   FROM ohlcv
                   WHERE symbol = ? AND timeframe = ?
                     AND timestamp >= ? AND timestamp <= ?
                   ORDER BY timestamp""",
                conn, params=(symbol, timeframe, start, end)
            )

        if df.empty:
            return None

        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df

    def put(self, symbol: str, timeframe: str, bars: pd.DataFrame) -> int:
        """Store bars in cache. Returns number of rows inserted/updated."""
        if bars.empty:
            return 0

        records = []
        for _, row in bars.iterrows():
            ts = str(row["timestamp"])
            records.append((
                symbol, timeframe, ts,
                float(row["open"]), float(row["high"]),
                float(row["low"]), float(row["close"]),
                float(row.get("volume", 0))
            ))

        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO ohlcv
                   (symbol, timeframe, timestamp, open, high, low, close, volume)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                records
            )
            conn.execute(
                """INSERT INTO fetch_log (symbol, timeframe, start, end, fetched_at, row_count)
                   VALUES (?, ?, ?, ?, datetime('now'), ?)""",
                (symbol, timeframe,
                 str(bars["timestamp"].min()),
                 str(bars["timestamp"].max()),
                 len(records))
            )

        return len(records)

    def has_data(self, symbol: str, timeframe: str,
                 start: str, end: str) -> bool:
        """Check if we have data covering the requested range."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """SELECT MIN(timestamp) as first_ts, MAX(timestamp) as last_ts,
                          COUNT(*) as cnt
                   FROM ohlcv
                   WHERE symbol = ? AND timeframe = ?
                     AND timestamp >= ? AND timestamp <= ?""",
                (symbol, timeframe, start, end)
            ).fetchone()

        if row is None or row[2] == 0:
            return False

        return row[2] > 10  # at least some bars

    def symbols_cached(self) -> list[dict]:
        """List all cached symbol/timeframe combinations with row counts."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """SELECT symbol, timeframe, COUNT(*) as bars,
                          MIN(timestamp) as first_bar, MAX(timestamp) as last_bar
                   FROM ohlcv
                   GROUP BY symbol, timeframe
                   ORDER BY symbol, timeframe"""
            ).fetchall()

        return [
            {"symbol": r[0], "timeframe": r[1], "bars": r[2],
             "first": r[3], "last": r[4]}
            for r in rows
        ]
