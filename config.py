"""Global configuration, defaults, and scoring weights."""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_CACHE_DB = PROJECT_ROOT / "data_cache.db"

# Default backtest settings
DEFAULT_CAPITAL = 100_000.0
DEFAULT_COMMISSION_PCT = 0.002       # 0.2% round-trip (stocks)
DEFAULT_SLIPPAGE_PCT = 0.001         # 0.1%

# FOREX-specific costs (per lot)
FOREX_SPREADS_PIPS = {
    "EURUSD": 0.8, "GBPUSD": 1.2, "USDJPY": 0.9, "GBPJPY": 2.0,
    "EURJPY": 1.5, "AUDJPY": 1.8, "NZDJPY": 2.2, "AUDUSD": 1.0,
    "NZDUSD": 1.5, "USDCAD": 1.2, "USDCHF": 1.0, "EURGBP": 1.0,
    "EURCHF": 1.5, "EURCAD": 2.0, "CADCHF": 2.5, "GBPCAD": 2.5,
    "GBPCHF": 2.0, "XAUUSD": 2.5,
}
FOREX_COMMISSION_PER_LOT = 3.50      # USD round-trip
FOREX_LOT_SIZE = 100_000
FOREX_PIP_VALUES = {
    "EURUSD": 10.0, "GBPUSD": 10.0, "AUDUSD": 10.0, "NZDUSD": 10.0,
    "USDCAD": 10.0 / 1.36, "USDCHF": 10.0 / 0.88,
    "USDJPY": 1000.0 / 150.0, "GBPJPY": 1000.0 / 150.0,
    "EURJPY": 1000.0 / 150.0, "AUDJPY": 1000.0 / 150.0,
    "NZDJPY": 1000.0 / 150.0,
}

# Blackbull watchlist symbols (from TradingView)
FOREX_PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "GBPJPY", "EURJPY", "AUDJPY",
    "NZDJPY", "EURGBP", "EURCHF", "EURCAD", "CADCHF", "GBPCAD",
    "GBPCHF", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF",
]
INDICES = ["XAUUSD", "NAS100", "SPX500", "US30", "DE40", "UK100", "JPN225"]
CURRENCY_FUTURES = {
    "DXY":  "FXOPEN:DXY",
    "JPYX": "PEPPERSTONE:JPYX",
    "EUR_FUT": "CME:6E1!",
    "GBP_FUT": "CME:6B1!",
    "CHF_FUT": "CME:6S1!",
    "CAD_FUT": "CME:6C1!",
    "AUD_FUT": "CME:6A1!",
    "NZD_FUT": "CME:6N1!",
}

# yfinance symbol mapping (Blackbull -> yfinance)
YFINANCE_MAP = {
    "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "USDJPY=X",
    "GBPJPY": "GBPJPY=X", "EURJPY": "EURJPY=X", "AUDJPY": "AUDJPY=X",
    "NZDJPY": "NZDJPY=X", "EURGBP": "EURGBP=X", "EURCHF": "EURCHF=X",
    "EURCAD": "EURCAD=X", "CADCHF": "CADCHF=X", "GBPCAD": "GBPCAD=X",
    "GBPCHF": "GBPCHF=X", "AUDUSD": "AUDUSD=X", "NZDUSD": "NZDUSD=X",
    "USDCAD": "USDCAD=X", "USDCHF": "USDCHF=X", "XAUUSD": "GC=F",
    "DXY": "DX-Y.NYB",
}

# Session times (EST/EDT hours)
SESSIONS = {
    "asia":   {"start": 18, "end": 1},    # 18:00-01:00 EST (prev day to current)
    "london": {"start": 1,  "end": 8},    # 01:00-08:00 EST
    "ny":     {"start": 8,  "end": 15},   # 08:00-15:00 EST
}
KILLZONES = {
    "london_kz": {"start": 1,  "end": 5},    # 01:00-05:00 EST
    "ny_kz":     {"start": 7,  "end": 11},   # 07:00-11:00 EST
    "ny_kz1":    {"start": 9,  "end": 11},   # 09:30-11:30 (equities open)
    "ny_kz2":    {"start": 13, "end": 15},   # 13:30-15:30 (power hour)
}

# Scoring system
SCORE_WEIGHTS = {
    "profit_factor":    0.20,
    "expectancy_r":     0.15,
    "sharpe_ratio":     0.15,
    "max_drawdown_pct": 0.15,
    "win_rate":         0.10,
    "total_trades":     0.10,
    "sortino_ratio":    0.10,
    "walk_forward_ratio": 0.05,
}
SCORE_RANGES = {
    "profit_factor":      (0.5, 4.0),
    "expectancy_r":       (-1.0, 3.0),
    "sharpe_ratio":       (-1.0, 5.0),
    "max_drawdown_pct":   (50.0, 2.0),   # inverted: lower=better
    "win_rate":           (0.25, 0.75),
    "total_trades":       (10, 200),
    "sortino_ratio":      (-1.0, 7.0),
    "walk_forward_ratio": (0.0, 1.0),
}

# Backtest targets (from CLAUDE.md)
TARGETS = {
    "max_drawdown_pct": 15.0,    # must be under
    "profit_factor": 1.8,         # must be over
    "expectancy_r": 0.5,          # must be over
    "total_trades": 100,          # must be over
}

# Timeframe multipliers for annualization
TF_BARS_PER_YEAR = {
    "1m":  252 * 6.5 * 60,    # stocks; forex: 252*24*60
    "5m":  252 * 6.5 * 12,
    "15m": 252 * 6.5 * 4,
    "1H":  252 * 6.5,
    "4H":  252 * 1.625,
    "1D":  252,
}
TF_BARS_PER_YEAR_FOREX = {
    "1m":  252 * 24 * 60,
    "5m":  252 * 24 * 12,
    "15m": 252 * 24 * 4,
    "1H":  252 * 24,
    "4H":  252 * 6,
    "1D":  252,
}
