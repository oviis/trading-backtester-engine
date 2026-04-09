#!/usr/bin/env python3
"""
Quant-Grade Backtesting Engine — CLI Entry Point

Standalone Python backtester. Zero Claude tokens at runtime.
Produces JSON/CSV metrics for later analysis.

Usage:
    python backtest.py --all
    python backtest.py -s volume_profile_sweep -S EURUSD,GBPJPY -t 5m,15m
    python backtest.py -s dealing_range -S GBPJPY -t 15m --walk-forward
    python backtest.py -s ripster_ema_trend -S RKLB -t 5m --monte-carlo 10000
    python backtest.py --all --validate --significance
    python backtest.py -s ripster_ema_trend --watchlist       # symbols from TradingView
    python backtest.py -s ttfm_pro -S AAPL,MSFT,NVDA -t 1H   # tech stocks
"""

import argparse
import subprocess
import sys
import json
from pathlib import Path
from datetime import datetime, timedelta

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from backtester.config import FOREX_PAIRS, RESULTS_DIR
from backtester.runner import BacktestRunner, STRATEGY_REGISTRY, _register_strategies
from backtester.output.writer import write_result_json, write_summary_csv, write_ranking_json
from backtester.output.visualizer import (
    plot_equity_curve, plot_monthly_heatmap, plot_trade_distribution, plot_monte_carlo,
)
from backtester.validation.monte_carlo import monte_carlo_simulation
from backtester.validation.significance import run_significance_tests
from backtester.validation.walk_forward import walk_forward
from backtester.validation.bias_checks import check_survivorship_bias


ALL_STRATEGIES = [
    "volume_profile_sweep", "dealing_range", "footprint_reversals",
    "ripster_ema_trend", "amd_7h_session", "momentum_squeeze", "ttfm_pro",
]

DEFAULT_FOREX_SYMBOLS = ["EURUSD", "GBPJPY", "EURJPY", "GBPUSD", "USDJPY", "AUDJPY"]
DEFAULT_STOCK_SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD"]
DEFAULT_TIMEFRAMES = ["5m", "15m", "1H"]

# Path to the TradingView watchlist fetcher script
TV_FETCH_SCRIPT = Path(__file__).parent.parent / "tradingview-mcp" / "scripts" / "fetch_watchlist.js"


def fetch_tv_watchlist(strip_broker: bool = True) -> list[str]:
    """Fetch symbols from the currently open TradingView watchlist via CDP."""
    if not TV_FETCH_SCRIPT.exists():
        print(f"ERROR: TradingView fetch script not found at {TV_FETCH_SCRIPT}")
        sys.exit(1)

    args = ["node", str(TV_FETCH_SCRIPT)]
    if strip_broker:
        args.append("--strip-broker")

    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        print("ERROR: TradingView watchlist fetch timed out. Is TradingView running with --remote-debugging-port=9222?")
        sys.exit(1)

    if result.returncode != 0:
        print(f"ERROR: Watchlist fetch failed: {result.stderr.strip()}")
        sys.exit(1)

    try:
        symbols = json.loads(result.stdout.strip())
    except json.JSONDecodeError:
        print(f"ERROR: Could not parse watchlist output: {result.stdout[:200]}")
        sys.exit(1)

    if not symbols:
        print("ERROR: Watchlist is empty. Make sure a watchlist is open in TradingView's right panel.")
        sys.exit(1)

    return symbols


def main():
    parser = argparse.ArgumentParser(
        description="Quant-Grade Backtesting Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python backtest.py --all
  python backtest.py -s volume_profile_sweep -S EURUSD,GBPJPY -t 15m
  python backtest.py -s dealing_range -S GBPJPY -t 15m --walk-forward
  python backtest.py --all --validate --monte-carlo 10000
  python backtest.py -s ripster_ema_trend --watchlist -t 1H
  python backtest.py -s ttfm_pro --stocks -t 1H,4H
        """
    )
    parser.add_argument("-s", "--strategy", type=str, default="",
                        help="Strategy name(s), comma-separated (or 'all')")
    parser.add_argument("-S", "--symbols", type=str, default="",
                        help="Symbol(s), comma-separated")
    parser.add_argument("-t", "--timeframes", type=str, default="15m",
                        help="Timeframe(s), comma-separated (1m,5m,15m,1H,4H,1D)")
    parser.add_argument("--start", type=str, default="",
                        help="Start date YYYY-MM-DD (default: 1 year ago)")
    parser.add_argument("--end", type=str, default="",
                        help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--capital", type=float, default=100_000,
                        help="Initial capital (default: 100000)")
    parser.add_argument("--source", type=str, default="yfinance",
                        help="Data source: yfinance, ccxt, csv, tradingview")
    parser.add_argument("--csv", type=str, default="",
                        help="Path to CSV file (overrides symbol/source)")
    parser.add_argument("--workers", type=int, default=0,
                        help="Max parallel workers (default: CPU count - 1)")
    parser.add_argument("--output-dir", type=str, default="",
                        help="Output directory (default: results/)")
    parser.add_argument("--params", type=str, default="",
                        help="Strategy params as JSON string")
    parser.add_argument("--all", action="store_true",
                        help="Run all strategies on default forex symbols")
    parser.add_argument("--stocks", action="store_true",
                        help="Use default tech stock symbols (AAPL, MSFT, NVDA, etc.)")
    parser.add_argument("--watchlist", action="store_true",
                        help="Fetch symbols from open TradingView watchlist (requires TV with debug port 9222)")
    parser.add_argument("--validate", action="store_true",
                        help="Run full validation suite (MC + significance)")
    parser.add_argument("--monte-carlo", type=int, default=0,
                        help="Run Monte Carlo with N simulations")
    parser.add_argument("--significance", action="store_true",
                        help="Run statistical significance tests")
    parser.add_argument("--walk-forward", action="store_true",
                        help="Run walk-forward optimization")
    parser.add_argument("--wf-train", type=int, default=6,
                        help="Walk-forward train period in months (default: 6)")
    parser.add_argument("--wf-test", type=int, default=1,
                        help="Walk-forward test period in months (default: 1)")
    parser.add_argument("-x", "--exclude", type=str, default="",
                        help="Strategy name(s) to exclude, comma-separated")
    parser.add_argument("--no-cache", action="store_true",
                        help="Force re-download data")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip generating charts")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose output")
    parser.add_argument("--cleanup", action="store_true",
                        help="Delete all results (JSON, CSV, PNG) and start fresh")
    parser.add_argument("--cleanup-cache", action="store_true",
                        help="Delete data cache (SQLite) to re-download all data")

    args = parser.parse_args()

    # Handle cleanup before anything else
    if args.cleanup or args.cleanup_cache:
        import shutil
        output_dir = Path(args.output_dir) if args.output_dir else RESULTS_DIR
        if args.cleanup:
            if output_dir.exists():
                count = len(list(output_dir.iterdir()))
                shutil.rmtree(output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                print(f"  Cleaned up {count} files from {output_dir}/")
            else:
                print(f"  Nothing to clean: {output_dir}/ does not exist")
        if args.cleanup_cache:
            from backtester.config import DATA_CACHE_DB
            cache_path = Path(DATA_CACHE_DB)
            if cache_path.exists():
                cache_path.unlink()
                print(f"  Deleted data cache: {cache_path}")
            else:
                print(f"  No cache to delete: {cache_path}")
        # If cleanup-only (no strategy flags), exit
        if not args.all and not args.strategy:
            print("  Done. Run again with -s or --all to start a fresh backtest.")
            sys.exit(0)

    _register_strategies()

    # Resolve strategies
    if args.all:
        strategies = ALL_STRATEGIES
    elif args.strategy:
        strategies = [s.strip() for s in args.strategy.split(",")]
    else:
        strategies = ["volume_profile_sweep"]

    # Exclude strategies
    if args.exclude:
        excluded = {s.strip() for s in args.exclude.split(",")}
        strategies = [s for s in strategies if s not in excluded]
        if not strategies:
            print("ERROR: All strategies were excluded.")
            sys.exit(1)

    # Validate strategy names
    for s in strategies:
        if s not in STRATEGY_REGISTRY:
            print(f"ERROR: Unknown strategy '{s}'. Available: {list(STRATEGY_REGISTRY.keys())}")
            sys.exit(1)

    # Resolve symbols
    if args.watchlist:
        print("  Fetching symbols from TradingView watchlist...")
        symbols = fetch_tv_watchlist(strip_broker=True)
        print(f"  Found {len(symbols)} symbols: {', '.join(symbols)}")
    elif args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",")]
    elif args.stocks:
        symbols = DEFAULT_STOCK_SYMBOLS
    elif args.all:
        symbols = DEFAULT_FOREX_SYMBOLS
    else:
        symbols = ["EURUSD"]

    # Timeframes
    timeframes = [t.strip() for t in args.timeframes.split(",")]

    # Dates
    end_date = args.end or datetime.now().strftime("%Y-%m-%d")
    start_date = args.start or (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")

    # Output dir
    output_dir = Path(args.output_dir) if args.output_dir else RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # Params
    params = json.loads(args.params) if args.params else {}

    # Workers
    workers = args.workers if args.workers > 0 else None

    print(f"\n{'#'*60}")
    print(f"  QUANT-GRADE BACKTESTING ENGINE")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*60}")
    print(f"  Strategies: {strategies}")
    print(f"  Symbols:    {symbols}")
    print(f"  Timeframes: {timeframes}")
    print(f"  Period:     {start_date} to {end_date}")
    print(f"  Capital:    ${args.capital:,.0f}")
    print(f"  Source:     {args.source}")
    print(f"  Output:     {output_dir}")
    print()

    # Survivorship bias check
    bias = check_survivorship_bias(symbols)
    if bias["warnings"]:
        for w in bias["warnings"]:
            print(f"  [BIAS WARNING] {w}")
        print()

    # Run backtests
    runner = BacktestRunner(max_workers=workers)
    results = runner.run_matrix(
        strategies=strategies, symbols=symbols, timeframes=timeframes,
        start=start_date, end=end_date, initial_capital=args.capital,
        params=params, source=args.source, csv_path=args.csv,
    )

    # Validation suite
    if args.validate or args.monte_carlo or args.significance:
        print("\n  Running validation suite...")
        for r in results:
            if not r.trades:
                continue

            if args.monte_carlo or args.validate:
                n_mc = args.monte_carlo if args.monte_carlo > 0 else 10_000
                mc = monte_carlo_simulation(r, n_simulations=n_mc)
                r.validation["monte_carlo"] = {
                    k: v for k, v in mc.items()
                    if k not in ("equity_paths", "final_equities", "max_drawdowns")
                }
                if not args.no_plots:
                    plot_monte_carlo(mc, r, output_dir)
                print(f"    MC: {r.strategy_name}/{r.symbol} — "
                      f"P(profit)={mc['probability_of_profit']:.1%}, "
                      f"DD95={mc['expected_max_dd_95']:.1f}%")

            if args.significance or args.validate:
                sig = run_significance_tests(r, n_strategies_tested=len(strategies))
                r.validation["significance"] = sig
                verdict = sig.get("overall", {}).get("verdict", "?")
                print(f"    Sig: {r.strategy_name}/{r.symbol} — {verdict} "
                      f"({sig['overall']['tests_passed']}/5 tests)")

    # Walk-forward
    if args.walk_forward:
        print("\n  Running walk-forward optimization...")
        for strat_name in strategies:
            for sym in symbols:
                for tf in timeframes:
                    strat_class = STRATEGY_REGISTRY[strat_name]
                    # Get bars from cache or fetch
                    from backtester.data.fetcher import fetch as fetch_data
                    from backtester.data.cache import DataCache
                    cache = DataCache()
                    bars = cache.get(sym, tf, start_date, end_date)
                    if bars is None or bars.empty:
                        try:
                            bars = fetch_data(sym, tf, start_date, end_date, source=args.source)
                            cache.put(sym, tf, bars)
                        except Exception as e:
                            print(f"    WF: {strat_name}/{sym}/{tf} — SKIP (data error: {e})")
                            continue

                    wf = walk_forward(
                        strat_class, bars, sym, tf,
                        train_months=args.wf_train, test_months=args.wf_test,
                        initial_capital=args.capital,
                    )
                    print(f"    WF: {strat_name}/{sym}/{tf} — "
                          f"Ratio={wf['walk_forward_ratio']:.3f} ({wf['robustness']}), "
                          f"{wf['total_windows']} windows, {wf['total_oos_trades']} OOS trades")

                    # Add to matching result
                    for r in results:
                        if r.strategy_name == strat_name and r.symbol == sym and r.timeframe == tf:
                            r.validation["walk_forward"] = wf
                            # Update score with WF ratio
                            if r.metrics:
                                r.metrics["walk_forward_ratio"] = wf["walk_forward_ratio"]
                                from backtester.metrics.scorer import score_metrics
                                r.score = score_metrics(r.metrics)

    # Write outputs
    print(f"\n  Writing results to {output_dir}/")
    for r in results:
        write_result_json(r, output_dir)

    write_summary_csv(results, output_dir)
    write_ranking_json(results, output_dir)

    # Generate plots
    if not args.no_plots:
        for r in results:
            if r.trades:
                plot_equity_curve(r, output_dir)
                plot_monthly_heatmap(r, output_dir)
                plot_trade_distribution(r, output_dir)

    # Print summary table
    print(f"\n{'='*90}")
    print(f"  {'Strategy':25s} {'Symbol':10s} {'TF':4s} {'Score':6s} {'Grade':5s} "
          f"{'PF':6s} {'DD%':6s} {'WR':6s} {'Trades':6s} {'ExpR':6s}")
    print(f"  {'-'*84}")
    for r in results:
        m = r.metrics or {}
        s = r.score or {}
        print(f"  {r.strategy_name:25s} {r.symbol:10s} {r.timeframe:4s} "
              f"{s.get('composite', 0):6.1f} {s.get('grade', 'X'):5s} "
              f"{m.get('profit_factor', 0):6.2f} {m.get('max_drawdown_pct', 0):6.1f} "
              f"{m.get('win_rate', 0):6.1%} {m.get('total_trades', 0):6d} "
              f"{m.get('expectancy_r', 0):6.2f}")
    print(f"{'='*90}")

    # Targets summary
    met = sum(1 for r in results if r.score and r.score.get("targets_met", {}).get("all_passed"))
    print(f"\n  All targets met: {met}/{len(results)} runs")
    print(f"  Top result: {results[0].strategy_name} / {results[0].symbol} / {results[0].timeframe} "
          f"— Score {results[0].score.get('composite', 0):.1f}" if results else "  No results.")
    print(f"\n  Results saved to: {output_dir}/")
    print(f"  Files: summary.csv, ranking.json, + per-run JSONs + PNGs")
    print()


if __name__ == "__main__":
    main()
