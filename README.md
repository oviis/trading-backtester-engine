# Quant-Grade Backtesting Engine

Standalone Python backtester for FOREX and equity strategies. Runs independently — zero Claude tokens at runtime. Produces structured JSON/CSV metrics for later analysis.

## Quick Start

```bash
cd /Users/ovi/backtester

# First time setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run all 7 strategies on default forex symbols
./run.sh --all

# Run only ripster + ttfm_pro
./run.sh -s ripster_ema_trend,ttfm_pro -t 1H,4H

# Results appear in results/
cat results/summary.csv
cat results/ranking.json
```

## CLI Usage

```bash
# Run all 7 strategies on default forex pairs (6) x default timeframes
./run.sh --all

# Single strategy, specific symbols and timeframe
./run.sh -s volume_profile_sweep -S EURUSD,GBPJPY -t 15m

# Multiple strategies and timeframes
./run.sh -s dealing_range,footprint_reversals -S GBPJPY -t 5m,15m

# Run only ripster + ttfm_pro, exclude the rest
./run.sh --all -x volume_profile_sweep,dealing_range,footprint_reversals,amd_7h_session,momentum_squeeze -t 1H,4H

# Tech stocks (default: AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AMD)
./run.sh -s ripster_ema_trend --stocks -t 1H,4H

# Specific stocks
./run.sh -s ttfm_pro -S AAPL,NVDA,TSLA -t 1H

# Full validation suite (Monte Carlo + significance tests)
./run.sh --all --validate

# Monte Carlo only (10,000 paths)
./run.sh -s ripster_ema_trend -S RKLB -t 5m --monte-carlo 10000

# Walk-forward optimization (6-month train, 1-month test windows)
./run.sh -s dealing_range -S GBPJPY -t 15m --walk-forward

# Custom walk-forward windows
./run.sh -s volume_profile_sweep -S EURUSD -t 5m --walk-forward --wf-train 12 --wf-test 2

# Statistical significance tests only
./run.sh -s momentum_squeeze -S RKLB -t 5m --significance

# Custom date range and capital
./run.sh -s volume_profile_sweep -S EURUSD -t 15m --start 2025-01-01 --end 2026-01-01 --capital 50000

# CSV data source
./run.sh -s ripster_ema_trend --csv /path/to/data.csv -t 5m

# Skip chart generation
./run.sh --all --no-plots

# Control parallelism
./run.sh --all --workers 4

# Verbose output
./run.sh --all -v
```

### TradingView Data Source

Use real chart data from TradingView Desktop instead of yfinance. Requires TradingView running with the debug port.

**Setup (one-time):**
```bash
# Launch TradingView with debug port enabled
./tradingview-mcp/scripts/launch_tv_debug_mac.sh

# Or manually: open TradingView, then restart it with:
# /Applications/TradingView.app/Contents/MacOS/TradingView --remote-debugging-port=9222
```

**Usage:**
```bash
# Fetch symbols from your open TradingView watchlist (e.g. Forex_blackbul)
# Open the watchlist panel in TradingView first, then:
./run.sh -s ripster_ema_trend,ttfm_pro --watchlist --source tradingview -t 1H,4H

# Tech stocks with TradingView data
./run.sh -s ripster_ema_trend --stocks --source tradingview -t 1H,4H

# Specific symbols with TradingView data
./run.sh -s ttfm_pro -S AAPL,NVDA --source tradingview -t 1H

# Watchlist symbols but yfinance data (default)
./run.sh -s ripster_ema_trend --watchlist -t 1H
```

Data fetched from TradingView gets cached in SQLite (`data_cache.db`), so subsequent runs are instant.

### Cleanup / Start Fresh

```bash
# Delete all results (JSON, CSV, PNG) — start fresh
./run.sh --cleanup

# Delete data cache to force re-download
./run.sh --cleanup-cache

# Cleanup + immediately run fresh backtest
./run.sh --cleanup -s ripster_ema_trend,ttfm_pro --stocks --source tradingview -t 1H,4H

# Nuclear option: wipe everything and re-run all
./run.sh --cleanup --cleanup-cache --all --source tradingview -t 1H,4H
```

### All CLI Flags

| Flag | Default | Description |
|------|---------|-------------|
| `-s, --strategy` | `volume_profile_sweep` | Strategy name(s), comma-separated |
| `-S, --symbols` | Default forex set | Symbol(s), comma-separated |
| `-t, --timeframes` | `15m` | Timeframe(s): 1m, 5m, 15m, 1H, 4H, 1D |
| `-x, --exclude` | — | Exclude strategy name(s), comma-separated |
| `--start` | 1 year ago | Start date (YYYY-MM-DD) |
| `--end` | Today | End date (YYYY-MM-DD) |
| `--capital` | 100,000 | Initial capital |
| `--source` | `yfinance` | Data source: yfinance, ccxt, csv, **tradingview** |
| `--csv` | — | Path to CSV file (overrides source) |
| `--workers` | CPU count - 1 | Max parallel workers |
| `--output-dir` | `results/` | Output directory |
| `--params` | — | Strategy params as JSON string |
| `--all` | false | Run all 7 strategies on default forex symbols |
| `--stocks` | false | Use default tech stocks (AAPL, MSFT, NVDA, etc.) |
| `--watchlist` | false | Fetch symbols from open TradingView watchlist |
| `--validate` | false | Full validation: MC 10k + significance |
| `--monte-carlo N` | 0 | Monte Carlo with N simulations |
| `--significance` | false | Statistical significance tests |
| `--walk-forward` | false | Walk-forward optimization |
| `--wf-train` | 6 | Walk-forward train period (months) |
| `--wf-test` | 1 | Walk-forward test period (months) |
| `--no-cache` | false | Force re-download data |
| `--no-plots` | false | Skip chart generation |
| `--cleanup` | false | Delete all results and start fresh |
| `--cleanup-cache` | false | Delete data cache (SQLite) |
| `-v, --verbose` | false | Verbose output |

## Strategies

| # | Strategy | Version | Focus | Key Confluences |
|---|----------|---------|-------|-----------------|
| 1 | **volume_profile_sweep** | — | FOREX session VP | 10-layer scoring: HTF bias, VWAP, sweep, delta divergence, absorption, imbalance, midnight sweep, ADX |
| 2 | **dealing_range** | — | FOREX DRT levels | DRT 25/50/75, HTF bias, killzone, midnight/session sweep, FVG |
| 3 | **footprint_reversals** | — | FOREX/Crypto | 7-layer confluence: HTF bias, midnight sweep, session sweep, EMA cloud, delta divergence, absorption, candle |
| 4 | **ripster_ema_trend** | V9 | Stocks/Forex | 1H EMA 34/50 cloud retest + 4H EMA21 bias + ADX + gates scoring |
| 5 | **amd_7h_session** | — | ES/Forex | 7am-3pm EST window + sweep + reversal + EMA |
| 6 | **momentum_squeeze** | — | Stocks/Forex | TTM squeeze + 4-layer scoring + 3-tranche exit |
| 7 | **ttfm_pro** | V2 | Forex | C2 displacement → CISD → C3/C4 retracement entry (Ali Khan DRT model) |

### Adding a New Strategy

Create a new file in `strategies/`:

```python
# strategies/my_strategy.py
from backtester.strategies.base import Strategy, Order, Side, OrderType

class MyStrategy(Strategy):
    name = "my_strategy"

    def required_indicators(self) -> list[dict]:
        return [
            {"type": "ema", "params": {"period": 20}, "name": "ema20"},
            {"type": "atr", "params": {"period": 14}, "name": "atr14"},
        ]

    def on_bar(self, bar, positions, indicators, risk_manager) -> list[Order]:
        # Your entry/exit logic here
        return []

    def on_position_update(self, position, bar, indicators) -> float | None:
        # Return new trail stop or None
        return None

    def max_positions(self) -> int:
        return 3

    def warmup_bars(self) -> int:
        return 50
```

Register it in `runner.py`'s `_register_strategies()` function.

## Architecture

### Engine: Vectorized + Event Hybrid

- **Vectorized**: All indicators pre-computed as numpy arrays (fast)
- **Event-driven**: Bar-by-bar order execution loop (accurate for pyramiding/partial exits)

### Execution Model (Lookahead-Free)

1. Orders from `on_bar(bar[i])` execute at `bar[i+1].open`
2. HTF indicators forward-filled with 1-bar lag
3. Volume profiles computed on completed sessions only
4. Walk-forward ensures train/test separation

### Parallel Execution

`ProcessPoolExecutor` runs (strategy x symbol x timeframe) combinations across CPU cores. Each worker is independent — fetches data, runs engine, computes metrics.

## Output

### Files Generated

| File | Description |
|------|-------------|
| `results/<strategy>_<symbol>_<tf>.json` | Full per-run metrics, trades, equity curve |
| `results/summary.csv` | One row per run, sortable by score |
| `results/ranking.json` | Global ranking + per-strategy breakdown |
| `results/*_equity.png` | Equity curve + drawdown overlay |
| `results/*_monthly.png` | Monthly returns heatmap |
| `results/*_trades.png` | R-multiple distribution |
| `results/*_monte_carlo.png` | MC fan chart + DD distribution |

### Scoring System (0-100)

| Metric | Weight | Range |
|--------|--------|-------|
| Profit Factor | 20% | 0.5 - 4.0 |
| Expectancy (R) | 15% | -1.0 - 3.0 |
| Sharpe Ratio | 15% | -1.0 - 5.0 |
| Max Drawdown | 15% | 50% - 2% (inverted) |
| Win Rate | 10% | 25% - 75% |
| Total Trades | 10% | 10 - 200 |
| Sortino Ratio | 10% | -1.0 - 7.0 |
| Walk-Forward Ratio | 5% | 0.0 - 1.0 |

**Grades:** A+ (80+), A (65+), B (50+), C (35+), X (<35)

### Target Thresholds

| Metric | Target |
|--------|--------|
| Max Drawdown | < 15% |
| Profit Factor | > 1.8 |
| Expectancy | > 0.5R |
| Total Trades | > 100 |

## Validation Suite

### Walk-Forward Optimization (`--walk-forward`)

Rolling train/test windows (default 6-month train, 1-month test). Optimizes params on train, locks and tests on test. Walk-forward ratio (test PF / train PF) > 0.5 = robust.

### Monte Carlo Simulation (`--monte-carlo N`)

N paths (default 10,000) via trade shuffling, return bootstrapping, and noise injection. Outputs percentile equity curves, max drawdown distribution, probability of ruin.

### Statistical Significance (`--significance`)

| Test | Threshold |
|------|-----------|
| t-test (mean return > 0) | p < 0.05 |
| Bootstrap Sharpe 95% CI | Lower bound > 0 |
| SQN (Van Tharp) | > 2.0 |
| Deflated Sharpe Ratio | > 0.95 |
| Minimum Backtest Length | MBL < actual bars |

### Bias Checks (automatic)

- Survivorship bias warning on removal of delisted symbols
- Lookahead bias scanner: entry timing, price range usage, perfect entry ratio

## Transaction Cost Model

FOREX pairs use pair-specific spreads from Blackbull broker:

| Pair | Spread (pips) |
|------|--------------|
| EURUSD | 0.5 |
| GBPUSD | 0.8 |
| USDJPY | 0.6 |
| GBPJPY | 1.5 |
| EURJPY | 0.8 |
| AUDUSD | 0.7 |
| Others | 1.0 - 3.0 |

Plus: commission ($3.50/lot RT), ATR-proportional slippage, sqrt market impact.

## Risk Management

- **Position sizing**: ATR-based, 1-2% risk per trade
- **Session scaling**: Asia -30%, London/NY overlap +20%
- **Daily range scaling**: Low vol day -30%, extreme vol -20%
- **Pyramiding**: Max 3 adds (50%/50%/25% of original), ATR-based triggers
- **Scale-out**: 40% at 1.5R, 30% at 3R, trail remaining 30%
- **Kill switches**: 3% daily loss, 10% max DD, 5 consecutive losses

## Project Structure

```
backtester/
├── run.sh                  # Standalone launcher (activates venv)
├── backtest.py             # CLI entry point
├── config.py               # All constants, scoring weights, forex spreads
├── engine.py               # Core hybrid engine (vectorized indicators + event execution)
├── runner.py               # Parallel ProcessPoolExecutor orchestrator
├── requirements.txt        # pandas, numpy, yfinance, matplotlib, scipy, ccxt
│
├── data/
│   ├── fetcher.py          # yfinance, ccxt, CSV, TradingView data fetching
│   ├── cache.py            # SQLite OHLCV cache
│   ├── quality.py          # Data quality checks (gaps, outliers, stale bars)
│   └── resampler.py        # Base-to-HTF resampling with lookahead prevention
│
├── indicators/             # 13 indicator modules
│   ├── ema.py              # EMA, SMA, DEMA, EMA clouds
│   ├── atr.py              # ATR, true range, daily range
│   ├── adx.py              # ADX / DMI
│   ├── rsi.py              # RSI, Stochastic RSI
│   ├── macd.py             # MACD
│   ├── bollinger.py        # Bollinger Bands
│   ├── keltner.py          # Keltner Channel
│   ├── squeeze.py          # TTM Squeeze (BB inside KC)
│   ├── session.py          # EST session detection, killzones, midnight open
│   ├── volume_profile.py   # Session VP: POC, VAH, VAL, HVN, LVN
│   ├── vwap.py             # Session VWAP + std dev bands
│   ├── sweep.py            # Liquidity sweep detection
│   ├── fvg.py              # Fair Value Gap, IFVG, breaker
│   ├── order_flow.py       # Delta proxy, CVD, absorption, imbalance, divergence
│   └── htf.py              # HTF bias, DRT levels (DRH/75/50/25/DRL)
│
├── strategies/             # 7 strategies
│   ├── base.py             # Strategy ABC + Order/Position/Bar/TradeRecord dataclasses
│   ├── volume_profile_sweep.py   # PRIMARY: 10-confluence FOREX VP strategy
│   ├── dealing_range.py
│   ├── footprint_reversals.py
│   ├── ripster_ema_trend.py      # V9: 1H EMA 34/50 cloud + 4H bias
│   ├── amd_7h_session.py
│   ├── momentum_squeeze.py
│   └── ttfm_pro.py               # V2: C2→CISD→C3/C4 state machine
│
├── risk/
│   ├── position_sizer.py   # ATR-based sizing with session/daily range scaling
│   ├── pyramiding.py       # Scale-in/out engine with ATR triggers
│   └── risk_manager.py     # Kill switches, correlation guard
│
├── costs/
│   └── transaction.py      # Forex/equity cost models (spread, commission, slippage)
│
├── metrics/
│   ├── calculator.py       # 40+ metrics from trades + equity curve
│   └── scorer.py           # Weighted composite score 0-100 with grades
│
├── validation/
│   ├── walk_forward.py     # Rolling train/test walk-forward optimization
│   ├── monte_carlo.py      # 10k path simulation (shuffle/bootstrap/noise)
│   ├── significance.py     # 5 statistical tests + overall verdict
│   └── bias_checks.py      # Lookahead + survivorship bias detection
│
├── output/
│   ├── writer.py           # JSON, CSV, ranking output
│   └── visualizer.py       # Equity curves, heatmaps, MC fan charts
│
└── results/                # Output directory (gitignored)
```

## Data Sources

### yfinance (default)

Forex symbols auto-mapped (e.g., `EURUSD` -> `EURUSD=X`). SQLite cache at `data_cache.db` avoids re-downloads. Max 60 days of 1m data, 730 days for higher TFs.

### TradingView (`--source tradingview`)

Reads OHLCV bars directly from TradingView Desktop via Chrome DevTools Protocol. This gives you the **exact same data** you see on your charts — broker-specific feeds, clean forex data, stocks, indices, crypto.

**How it works:**
1. TradingView must be running with `--remote-debugging-port=9222`
2. The backtester navigates the chart to each symbol/timeframe via CDP
3. Reads ALL loaded bars from chart memory (typically 5,000-20,000 bars)
4. Data gets cached in SQLite — subsequent runs are instant

**Requirements:**
- TradingView Desktop (not web) — launched with debug port
- `node` available on PATH (for the CDP bridge script)
- `chrome-remote-interface` npm package (installed in `tradingview-mcp/`)

### ccxt

Crypto exchange data via `ccxt` library. Use `--source ccxt`.

### CSV

Custom CSV files via `--source csv --csv /path/to/file.csv`. Flexible column detection.

### Supported Watchlist (Forex_Blackbull)

- **17 Forex pairs**: EURUSD, GBPUSD, USDJPY, GBPJPY, EURJPY, AUDUSD, AUDJPY, NZDUSD, NZDJPY, USDCAD, USDCHF, EURGBP, EURAUD, GBPAUD, EURNZD, GBPNZD, CADJPY
- **7 Indices**: US30, US500, US100, DE40, UK100, JP225, AU200
- **8 Default tech stocks** (via `--stocks`): AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AMD

## Dependencies

```
pandas>=2.0
numpy>=1.24
yfinance>=0.2.31
matplotlib>=3.7
scipy>=1.11
ccxt>=4.0
```
