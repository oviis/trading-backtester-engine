"""
Monte Carlo simulation: randomize trade sequences to understand
the range of possible outcomes from the same strategy.

Methods:
1. Trade shuffling: randomize trade order
2. Bootstrap: sample with replacement from trade returns
3. Noise injection: add random noise to entry/exit prices
"""

from __future__ import annotations
import numpy as np
from backtester.strategies.base import BacktestResult, TradeRecord


def monte_carlo_simulation(result: BacktestResult,
                           n_simulations: int = 10_000,
                           method: str = "shuffle") -> dict:
    """
    Run Monte Carlo simulation on backtest trades.

    Args:
        result: BacktestResult with trades
        n_simulations: number of simulated paths
        method: "shuffle" | "bootstrap" | "noise"

    Returns:
        {"equity_paths": list of equity curves (sampled),
         "final_equities": list of final equity values,
         "max_drawdowns": list of max DD per path,
         "percentiles": {5, 25, 50, 75, 95} for final equity,
         "probability_of_profit": fraction of paths ending profitable,
         "probability_of_ruin": fraction hitting DD > 50%,
         "expected_max_dd_95": 95th percentile max drawdown}
    """
    trades = result.trades
    if not trades or len(trades) < 5:
        return _empty_mc()

    initial = result.initial_capital
    pnls = np.array([t.pnl for t in trades])
    n_trades = len(pnls)

    final_equities = np.zeros(n_simulations)
    max_drawdowns = np.zeros(n_simulations)
    # Store sampled paths (only subset for visualization)
    n_paths_to_store = min(200, n_simulations)
    equity_paths = np.zeros((n_paths_to_store, n_trades + 1))
    equity_paths[:, 0] = initial

    rng = np.random.default_rng(42)

    for i in range(n_simulations):
        if method == "shuffle":
            sim_pnls = rng.permutation(pnls)
        elif method == "bootstrap":
            sim_pnls = rng.choice(pnls, size=n_trades, replace=True)
        elif method == "noise":
            noise = rng.normal(0, np.std(pnls) * 0.1, size=n_trades)
            sim_pnls = pnls + noise
        else:
            sim_pnls = rng.permutation(pnls)

        # Build equity curve
        equity = initial
        peak = initial
        max_dd = 0.0

        for j, pnl in enumerate(sim_pnls):
            equity += pnl
            peak = max(peak, equity)
            dd = (peak - equity) / peak * 100 if peak > 0 else 0
            max_dd = max(max_dd, dd)

            if i < n_paths_to_store:
                equity_paths[i, j + 1] = equity

        final_equities[i] = equity
        max_drawdowns[i] = max_dd

    # Percentiles
    percentiles = {
        f"p{p}": round(float(np.percentile(final_equities, p)), 2)
        for p in [5, 25, 50, 75, 95]
    }

    return {
        "n_simulations": n_simulations,
        "method": method,
        "n_trades": n_trades,
        "equity_paths": equity_paths.tolist(),
        "final_equities": final_equities.tolist(),
        "max_drawdowns": max_drawdowns.tolist(),
        "percentiles": percentiles,
        "mean_final_equity": round(float(np.mean(final_equities)), 2),
        "probability_of_profit": round(float(np.mean(final_equities > initial)), 4),
        "probability_of_ruin": round(float(np.mean(max_drawdowns > 50)), 4),
        "expected_max_dd_50": round(float(np.percentile(max_drawdowns, 50)), 2),
        "expected_max_dd_95": round(float(np.percentile(max_drawdowns, 95)), 2),
        "expected_max_dd_99": round(float(np.percentile(max_drawdowns, 99)), 2),
    }


def _empty_mc() -> dict:
    return {
        "n_simulations": 0, "method": "", "n_trades": 0,
        "equity_paths": [], "final_equities": [], "max_drawdowns": [],
        "percentiles": {}, "mean_final_equity": 0,
        "probability_of_profit": 0, "probability_of_ruin": 0,
        "expected_max_dd_50": 0, "expected_max_dd_95": 0, "expected_max_dd_99": 0,
    }
