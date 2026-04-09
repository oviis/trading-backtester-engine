"""Output writers: JSON per-run, summary CSV, ranking JSON."""

from __future__ import annotations
import json
import csv
from pathlib import Path
from dataclasses import asdict
from datetime import datetime
from backtester.strategies.base import BacktestResult


def write_result_json(result: BacktestResult, output_dir: Path) -> Path:
    """Write full backtest result to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{result.strategy_name}_{result.symbol}_{result.timeframe}.json"
    filepath = output_dir / filename

    data = {
        "meta": {
            "strategy": result.strategy_name,
            "version": result.strategy_version,
            "symbol": result.symbol,
            "timeframe": result.timeframe,
            "start": result.start_date,
            "end": result.end_date,
            "initial_capital": result.initial_capital,
            "final_equity": result.final_equity,
            "params": result.params,
            "generated_at": datetime.now().isoformat(),
        },
        "metrics": result.metrics,
        "score": result.score,
        "validation": result.validation,
        "trades": [
            {
                "id": t.id, "entry_time": t.entry_time, "exit_time": t.exit_time,
                "side": t.side, "entry_price": t.entry_price,
                "exit_price": t.exit_price, "qty": t.qty,
                "pnl": t.pnl, "pnl_pct": t.pnl_pct,
                "r_multiple": t.r_multiple, "bars_held": t.bars_held,
                "exit_reason": t.exit_reason, "label": t.label,
            }
            for t in result.trades
        ],
        "equity_curve": [
            {"bar": e.bar_index, "ts": e.timestamp,
             "equity": round(e.equity, 2), "dd_pct": round(e.drawdown_pct, 2)}
            for e in result.equity_curve[::max(1, len(result.equity_curve) // 500)]
            # Sample to ~500 points for file size
        ],
    }

    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=str)

    return filepath


def write_summary_csv(results: list[BacktestResult], output_dir: Path) -> Path:
    """Write one-row-per-run summary CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / "summary.csv"

    fields = [
        "strategy", "symbol", "timeframe", "score", "grade",
        "pnl_pct", "profit_factor", "max_dd_pct", "sharpe",
        "sortino", "win_rate", "trades", "expectancy_r", "sqn",
        "total_costs", "targets_all_met",
    ]

    rows = []
    for r in results:
        m = r.metrics or {}
        s = r.score or {}
        rows.append({
            "strategy": r.strategy_name,
            "symbol": r.symbol,
            "timeframe": r.timeframe,
            "score": s.get("composite", 0),
            "grade": s.get("grade", "X"),
            "pnl_pct": m.get("net_profit_pct", 0),
            "profit_factor": m.get("profit_factor", 0),
            "max_dd_pct": m.get("max_drawdown_pct", 0),
            "sharpe": m.get("sharpe_ratio", 0),
            "sortino": m.get("sortino_ratio", 0),
            "win_rate": m.get("win_rate", 0),
            "trades": m.get("total_trades", 0),
            "expectancy_r": m.get("expectancy_r", 0),
            "sqn": m.get("sqn", 0),
            "total_costs": round(
                m.get("total_commission", 0) + m.get("total_slippage", 0) + m.get("total_spread_cost", 0), 2
            ),
            "targets_all_met": s.get("targets_met", {}).get("all_passed", False),
        })

    # Sort by score descending
    rows.sort(key=lambda x: x["score"], reverse=True)

    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    return filepath


def write_ranking_json(results: list[BacktestResult], output_dir: Path) -> Path:
    """Write global ranking with per-strategy breakdown."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / "ranking.json"

    ranked = sorted(results, key=lambda r: r.score.get("composite", 0), reverse=True)

    rankings = []
    for i, r in enumerate(ranked):
        rankings.append({
            "rank": i + 1,
            "strategy": r.strategy_name,
            "symbol": r.symbol,
            "timeframe": r.timeframe,
            "score": r.score.get("composite", 0),
            "grade": r.score.get("grade", "X"),
            "pf": r.metrics.get("profit_factor", 0),
            "dd": r.metrics.get("max_drawdown_pct", 0),
            "trades": r.metrics.get("total_trades", 0),
        })

    # Per-strategy aggregation
    by_strategy = {}
    for r in results:
        name = r.strategy_name
        if name not in by_strategy:
            by_strategy[name] = {"scores": [], "best": None, "best_score": 0}
        score = r.score.get("composite", 0)
        by_strategy[name]["scores"].append(score)
        if score > by_strategy[name]["best_score"]:
            by_strategy[name]["best_score"] = score
            by_strategy[name]["best"] = {
                "symbol": r.symbol, "timeframe": r.timeframe, "score": score
            }

    for name in by_strategy:
        by_strategy[name]["avg_score"] = round(
            sum(by_strategy[name]["scores"]) / len(by_strategy[name]["scores"]), 1
        )
        del by_strategy[name]["scores"]
        del by_strategy[name]["best_score"]

    # Targets summary
    targets = {
        "dd_under_15": sum(1 for r in results if r.metrics.get("max_drawdown_pct", 100) < 15),
        "pf_over_1_8": sum(1 for r in results if r.metrics.get("profit_factor", 0) > 1.8),
        "expectancy_over_0_5r": sum(1 for r in results if r.metrics.get("expectancy_r", 0) > 0.5),
        "trades_over_100": sum(1 for r in results if r.metrics.get("total_trades", 0) > 100),
        "all_targets_met": sum(1 for r in results if r.score.get("targets_met", {}).get("all_passed", False)),
    }

    data = {
        "generated_at": datetime.now().isoformat(),
        "total_runs": len(results),
        "rankings": rankings,
        "by_strategy": by_strategy,
        "targets_summary": targets,
    }

    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=str)

    return filepath
