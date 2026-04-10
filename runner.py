"""Parallel execution orchestrator: run N backtests across CPU cores."""

from __future__ import annotations
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from backtester.strategies.base import BacktestResult
from backtester.engine import BacktestEngine
from backtester.metrics.calculator import compute_metrics
from backtester.metrics.scorer import score_metrics
from backtester.data.fetcher import fetch
from backtester.data.cache import DataCache
from backtester.data.quality import check_quality
from backtester.costs.transaction import ForexCostModel, EquityCostModel


# Strategy registry
STRATEGY_REGISTRY = {}

def _register_strategies():
    """Register active strategies. Inactive ones live in strategies/_inactive/."""
    from backtester.strategies.ripster_ema_trend import RipsterEmaTrend
    from backtester.strategies.ttfm_pro import TtfmPro
    from backtester.strategies.multi_fractal_model import MultiFractalModel

    STRATEGY_REGISTRY.update({
        "ripster_ema_trend": RipsterEmaTrend,
        "ttfm_pro": TtfmPro,
        "multi_fractal_model": MultiFractalModel,
    })


def _register_inactive(name: str):
    """Lazy-load one inactive strategy by name (for reactivation)."""
    import importlib
    mod = importlib.import_module(f"backtester.strategies._inactive.{name}")
    cls_map = {
        "volume_profile_sweep": "VolumeProfileSweep",
        "dealing_range": "DealingRange",
        "footprint_reversals": "FootprintReversals",
        "amd_7h_session": "AMD7hSession",
        "momentum_squeeze": "MomentumSqueeze",
    }
    cls = getattr(mod, cls_map[name])
    STRATEGY_REGISTRY[name] = cls


def _is_forex(symbol: str) -> bool:
    forex_parts = {"USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD", "XAU"}
    upper = symbol.upper().replace("=X", "")
    return any(part in upper for part in forex_parts)


def _run_single(strategy_name: str, symbol: str, timeframe: str,
                start: str, end: str, initial_capital: float,
                params: dict, source: str, csv_path: str) -> BacktestResult:
    """Run a single backtest (called in worker process)."""
    _register_strategies()

    strategy_class = STRATEGY_REGISTRY[strategy_name]
    strategy = strategy_class(**params) if params else strategy_class()

    # Fetch data
    cache = DataCache()
    bars = cache.get(symbol, timeframe, start, end)

    if bars is None or bars.empty:
        if source == "csv" and csv_path:
            from backtester.data.fetcher import load_csv
            bars = load_csv(csv_path)
        else:
            bars = fetch(symbol, timeframe, start, end, source=source)
            cache.put(symbol, timeframe, bars)

    if bars.empty or len(bars) < strategy.warmup_bars() + 50:
        return BacktestResult(
            strategy_name=strategy_name, strategy_version=strategy.version,
            symbol=symbol, timeframe=timeframe, start_date=start, end_date=end,
            initial_capital=initial_capital, final_equity=initial_capital,
            params=strategy.default_params(), trades=[], equity_curve=[],
            metrics={"error": f"Insufficient data: {len(bars)} bars"},
        )

    # Quality check
    quality = check_quality(bars, symbol, timeframe)
    if not quality.passed:
        print(f"  [WARN] Data quality issues for {symbol} {timeframe}: {quality.issues}")

    is_fx = _is_forex(symbol)
    cost_model = ForexCostModel() if is_fx else EquityCostModel()

    engine = BacktestEngine(
        strategy=strategy, bars=bars, symbol=symbol, timeframe=timeframe,
        initial_capital=initial_capital, cost_model=cost_model, is_forex=is_fx,
    )

    result = engine.run()
    result.metrics = compute_metrics(result, is_fx)
    result.score = score_metrics(result.metrics)

    return result


class BacktestRunner:
    """Orchestrate parallel backtests across strategies x symbols x timeframes."""

    def __init__(self, max_workers: int | None = None):
        self.max_workers = max_workers or max(1, os.cpu_count() - 1)
        _register_strategies()

    def run_matrix(self, strategies: list[str], symbols: list[str],
                   timeframes: list[str], start: str, end: str,
                   initial_capital: float = 100_000,
                   params: dict | None = None,
                   source: str = "yfinance",
                   csv_path: str = "") -> list[BacktestResult]:
        """Run all combinations in parallel."""
        jobs = list(product(strategies, symbols, timeframes))
        total = len(jobs)
        results = []

        print(f"\n{'='*60}")
        print(f"  BACKTEST MATRIX: {len(strategies)} strategies x {len(symbols)} symbols x {len(timeframes)} TFs")
        print(f"  Total runs: {total} | Workers: {self.max_workers}")
        print(f"  Period: {start} to {end} | Capital: ${initial_capital:,.0f}")
        print(f"{'='*60}\n")

        t0 = time.time()

        if total == 1:
            # Single run, no multiprocessing overhead
            strat, sym, tf = jobs[0]
            print(f"  [1/1] {strat} | {sym} | {tf} ...")
            r = _run_single(strat, sym, tf, start, end, initial_capital,
                            params or {}, source, csv_path)
            results.append(r)
        else:
            with ProcessPoolExecutor(max_workers=self.max_workers) as pool:
                future_to_job = {}
                for strat, sym, tf in jobs:
                    f = pool.submit(
                        _run_single, strat, sym, tf, start, end,
                        initial_capital, params or {}, source, csv_path
                    )
                    future_to_job[f] = (strat, sym, tf)

                completed = 0
                for future in as_completed(future_to_job):
                    strat, sym, tf = future_to_job[future]
                    completed += 1
                    try:
                        r = future.result()
                        results.append(r)
                        score = r.score.get("composite", 0) if r.score else 0
                        grade = r.score.get("grade", "X") if r.score else "X"
                        trades = r.metrics.get("total_trades", 0) if r.metrics else 0
                        print(f"  [{completed}/{total}] {strat:25s} | {sym:10s} | {tf:4s} | "
                              f"Score: {score:5.1f} ({grade}) | Trades: {trades}")
                    except Exception as e:
                        print(f"  [{completed}/{total}] {strat} | {sym} | {tf} | ERROR: {e}")

        elapsed = time.time() - t0
        print(f"\n{'='*60}")
        print(f"  Completed {len(results)}/{total} runs in {elapsed:.1f}s")
        print(f"{'='*60}\n")

        # Sort by score
        results.sort(key=lambda r: r.score.get("composite", 0) if r.score else 0, reverse=True)
        return results
