"""
Walk-Forward Optimization: rolling train/test windows.

Prevents curve-fitting by optimizing on train data, testing on unseen data,
then stitching test results to form the true out-of-sample equity curve.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from backtester.engine import BacktestEngine
from backtester.strategies.base import Strategy, BacktestResult
from backtester.metrics.calculator import compute_metrics
from backtester.metrics.scorer import score_metrics


def walk_forward(strategy_class: type, bars: pd.DataFrame,
                 symbol: str, timeframe: str,
                 train_months: int = 6, test_months: int = 1,
                 param_grid: dict | None = None,
                 initial_capital: float = 100_000,
                 is_forex: bool = True) -> dict:
    """
    Run walk-forward optimization.

    |---Train 1---|--Test 1--|
          |---Train 2---|--Test 2--|
                |---Train 3---|--Test 3--|

    Args:
        strategy_class: Strategy subclass to instantiate
        bars: full OHLCV DataFrame
        param_grid: dict of {param_name: [values]} for optimization
        train_months: months of training data
        test_months: months of test data

    Returns:
        {"windows": list of window results,
         "stitched_equity": combined test equity curve,
         "stitched_metrics": metrics on stitched results,
         "walk_forward_ratio": test_pf / train_pf,
         "robustness": ratio > 0.5 means robust}
    """
    ts = pd.to_datetime(bars["timestamp"])
    start_date = ts.min()
    end_date = ts.max()

    train_delta = pd.DateOffset(months=train_months)
    test_delta = pd.DateOffset(months=test_months)

    windows = []
    all_test_trades = []
    current_start = start_date

    while current_start + train_delta + test_delta <= end_date:
        train_end = current_start + train_delta
        test_end = train_end + test_delta

        train_mask = (ts >= current_start) & (ts < train_end)
        test_mask = (ts >= train_end) & (ts < test_end)

        train_bars = bars[train_mask].reset_index(drop=True)
        test_bars = bars[test_mask].reset_index(drop=True)

        if len(train_bars) < 100 or len(test_bars) < 20:
            current_start += test_delta
            continue

        # Optimize on train set
        best_params = {}
        best_train_score = -1
        best_train_metrics = {}

        if param_grid:
            # Grid search
            param_combos = _param_combinations(param_grid)
            for params in param_combos:
                strategy = strategy_class(**params)
                engine = BacktestEngine(
                    strategy, train_bars, symbol, timeframe,
                    initial_capital, is_forex=is_forex
                )
                result = engine.run()
                result.metrics = compute_metrics(result, is_forex)
                result.score = score_metrics(result.metrics)
                s = result.score.get("composite", 0)
                if s > best_train_score:
                    best_train_score = s
                    best_params = params
                    best_train_metrics = result.metrics
        else:
            best_params = strategy_class().default_params() if hasattr(strategy_class, 'default_params') else {}
            strategy = strategy_class(**best_params)
            engine = BacktestEngine(
                strategy, train_bars, symbol, timeframe,
                initial_capital, is_forex=is_forex
            )
            result = engine.run()
            result.metrics = compute_metrics(result, is_forex)
            best_train_score = score_metrics(result.metrics).get("composite", 0)
            best_train_metrics = result.metrics

        # Test with locked params
        strategy = strategy_class(**best_params)
        engine = BacktestEngine(
            strategy, test_bars, symbol, timeframe,
            initial_capital, is_forex=is_forex
        )
        test_result = engine.run()
        test_result.metrics = compute_metrics(test_result, is_forex)
        test_result.score = score_metrics(test_result.metrics)

        all_test_trades.extend(test_result.trades)

        windows.append({
            "train_start": str(current_start),
            "train_end": str(train_end),
            "test_start": str(train_end),
            "test_end": str(test_end),
            "best_params": best_params,
            "train_score": best_train_score,
            "train_pf": best_train_metrics.get("profit_factor", 0),
            "test_score": test_result.score.get("composite", 0),
            "test_pf": test_result.metrics.get("profit_factor", 0),
            "test_trades": test_result.metrics.get("total_trades", 0),
        })

        current_start += test_delta

    # Walk-forward ratio
    train_pfs = [w["train_pf"] for w in windows if w["train_pf"] > 0]
    test_pfs = [w["test_pf"] for w in windows if w["test_pf"] > 0]

    avg_train_pf = np.mean(train_pfs) if train_pfs else 0
    avg_test_pf = np.mean(test_pfs) if test_pfs else 0
    wf_ratio = avg_test_pf / avg_train_pf if avg_train_pf > 0 else 0

    return {
        "windows": windows,
        "total_windows": len(windows),
        "avg_train_score": round(np.mean([w["train_score"] for w in windows]), 1) if windows else 0,
        "avg_test_score": round(np.mean([w["test_score"] for w in windows]), 1) if windows else 0,
        "walk_forward_ratio": round(wf_ratio, 4),
        "robustness": "ROBUST" if wf_ratio > 0.5 else "FRAGILE",
        "total_oos_trades": len(all_test_trades),
    }


def _param_combinations(grid: dict) -> list[dict]:
    """Generate all combinations from parameter grid."""
    keys = list(grid.keys())
    values = list(grid.values())

    combos = [{}]
    for key, vals in zip(keys, values):
        new_combos = []
        for combo in combos:
            for v in vals:
                new_combo = combo.copy()
                new_combo[key] = v
                new_combos.append(new_combo)
        combos = new_combos

    return combos
