# CLAUDE.md — Python Backtester

## Active Strategies (3 of 8 — focus mode)

| Strategy | Version | File | Best Result |
|----------|---------|------|-------------|
| ripster_ema_trend | V10 | `strategies/ripster_ema_trend.py` | USDJPY 1H: 87 trades, 79% WR, PF 2.67 |
| ttfm_pro | V4 | `strategies/ttfm_pro.py` | ASTS 1H: 14 trades, 64% WR, PF 2.60 |
| multi_fractal_model | V5 | `strategies/multi_fractal_model.py` | GBPJPY 1H: 43 trades, 74% WR, PF 2.35 |

5 inactive in `strategies/_inactive/`. Reactivate: update `_register_strategies()` in `runner.py`.

## Quick Run

```bash
./run.sh -s ripster_ema_trend,ttfm_pro -S USDJPY,EURUSD,SNOW,ACHR,NVDA,SMCI -t 1H,4H --no-plots
./run.sh -s ripster_ema_trend --stocks -t 1H --no-plots
./run.sh -s ripster_ema_trend --watchlist --source tradingview -t 1H,4H --no-plots
./run.sh --cleanup        # wipe results
./run.sh --cleanup-cache  # wipe data cache + results
```

## Results

- `results/summary.csv` — all runs sorted by score
- `results/ranking.json` — structured ranking
- `results/<strategy>_<symbol>_<tf>.json` — per-run detail with trades

## Key Paths

| What | Where |
|------|-------|
| Strategies | `strategies/<name>.py` (`on_bar()` logic) |
| Engine | `engine.py` (bar loop, indicator precompute, order execution) |
| Position sizer | `risk/position_sizer.py` (forex: divides by lot_size 100k) |
| Indicators | `indicators/<name>.py` |
| Data fetcher | `data/fetcher.py` (yfinance or tradingview source) |
| Data cache | `data/cache.py` (SQLite) |
| Runner registry | `runner.py` (STRATEGY_REGISTRY dict) |

## Feedback Loop (backtester → live strategies)

```bash
cd /Users/ovi/claude/trading
python scripts/feedback_loop.py status        # versions + top backtest results
python scripts/feedback_loop.py best-pairs    # optimal watchlist for TradingView
python scripts/feedback_loop.py compare ripster_ema_trend  # deep dive one strategy
python scripts/feedback_loop.py pull-results  # snapshot results to trading/feedback/
```

## Sync (live → backtester)

```bash
cd /Users/ovi/claude/trading
python scripts/sync_backtester.py --diff      # show version mismatches
python scripts/sync_backtester.py --scaffold <name>  # create new strategy skeleton
```
