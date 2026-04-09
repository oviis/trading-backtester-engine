"""Visualization: equity curves, drawdown, monthly heatmap, MC fan chart."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from backtester.strategies.base import BacktestResult


def plot_equity_curve(result: BacktestResult, output_dir: Path) -> Path:
    """Plot equity curve with drawdown overlay."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from datetime import datetime

    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"{result.strategy_name}_{result.symbol}_{result.timeframe}_equity.png"

    equity = result.equity_curve
    if not equity:
        return filepath

    timestamps = []
    for e in equity:
        try:
            timestamps.append(datetime.fromisoformat(e.timestamp.replace("Z", "+00:00")))
        except Exception:
            timestamps.append(datetime.now())

    equities = [e.equity for e in equity]
    drawdowns = [e.drawdown_pct for e in equity]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[3, 1],
                                    sharex=True)

    # Equity curve
    ax1.plot(timestamps, equities, color="#2196F3", linewidth=1.2, label="Equity")
    ax1.axhline(y=result.initial_capital, color="gray", linestyle="--", alpha=0.5,
                label=f"Initial: ${result.initial_capital:,.0f}")
    ax1.fill_between(timestamps, result.initial_capital, equities,
                     where=[e > result.initial_capital for e in equities],
                     alpha=0.15, color="green")
    ax1.fill_between(timestamps, result.initial_capital, equities,
                     where=[e < result.initial_capital for e in equities],
                     alpha=0.15, color="red")
    ax1.set_ylabel("Equity ($)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    m = result.metrics or {}
    title = (f"{result.strategy_name} | {result.symbol} {result.timeframe} | "
             f"PF: {m.get('profit_factor', 0):.2f} | "
             f"Sharpe: {m.get('sharpe_ratio', 0):.2f} | "
             f"DD: {m.get('max_drawdown_pct', 0):.1f}% | "
             f"Score: {result.score.get('composite', 0):.0f} ({result.score.get('grade', 'X')})")
    ax1.set_title(title, fontsize=11)

    # Drawdown
    ax2.fill_between(timestamps, 0, [-d for d in drawdowns], color="#F44336", alpha=0.4)
    ax2.plot(timestamps, [-d for d in drawdowns], color="#F44336", linewidth=0.8)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return filepath


def plot_monthly_heatmap(result: BacktestResult, output_dir: Path) -> Path:
    """Plot monthly returns heatmap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"{result.strategy_name}_{result.symbol}_{result.timeframe}_monthly.png"

    monthly = result.metrics.get("monthly_returns", [])
    if not monthly:
        return filepath

    # Parse into year x month grid
    years = {}
    for m in monthly:
        parts = m["month"].split("-")
        year, month = int(parts[0]), int(parts[1])
        if year not in years:
            years[year] = [None] * 12
        years[year][month - 1] = m["pnl"]

    year_labels = sorted(years.keys())
    data = []
    for y in year_labels:
        row = [years[y][m] if years[y][m] is not None else 0 for m in range(12)]
        data.append(row)

    data = np.array(data)
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, ax = plt.subplots(figsize=(12, max(3, len(year_labels) * 0.8)))
    vmax = max(abs(data.min()), abs(data.max())) if data.size > 0 else 1
    im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(12))
    ax.set_xticklabels(month_labels)
    ax.set_yticks(range(len(year_labels)))
    ax.set_yticklabels(year_labels)

    # Annotate cells
    for i in range(len(year_labels)):
        for j in range(12):
            val = data[i, j]
            if val != 0:
                color = "white" if abs(val) > vmax * 0.6 else "black"
                ax.text(j, i, f"${val:,.0f}", ha="center", va="center",
                        fontsize=8, color=color)

    ax.set_title(f"{result.strategy_name} | {result.symbol} | Monthly P&L")
    fig.colorbar(im, ax=ax, label="P&L ($)")
    fig.tight_layout()
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return filepath


def plot_trade_distribution(result: BacktestResult, output_dir: Path) -> Path:
    """Plot R-multiple distribution histogram."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"{result.strategy_name}_{result.symbol}_{result.timeframe}_rdist.png"

    r_multiples = [t.r_multiple for t in result.trades]
    if not r_multiples:
        return filepath

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#4CAF50" if r > 0 else "#F44336" for r in r_multiples]
    ax.bar(range(len(r_multiples)), r_multiples, color=colors, width=0.8, alpha=0.7)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.axhline(y=np.mean(r_multiples), color="#2196F3", linestyle="--",
               label=f"Avg: {np.mean(r_multiples):.2f}R")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("R-Multiple")
    ax.set_title(f"{result.strategy_name} | {result.symbol} | Trade R-Multiples")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return filepath


def plot_monte_carlo(mc_results: dict, result: BacktestResult,
                     output_dir: Path) -> Path:
    """Plot Monte Carlo simulation fan chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"{result.strategy_name}_{result.symbol}_{result.timeframe}_mc.png"

    paths = mc_results.get("equity_paths", [])
    if not paths:
        return filepath

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Fan chart
    paths_arr = np.array(paths)
    x = range(paths_arr.shape[1])

    percentiles = [5, 25, 50, 75, 95]
    colors = ["#F44336", "#FF9800", "#2196F3", "#FF9800", "#F44336"]
    alphas = [0.15, 0.25, 1.0, 0.25, 0.15]

    for p, c, a in zip(percentiles, colors, alphas):
        vals = np.percentile(paths_arr, p, axis=0)
        if a == 1.0:
            ax1.plot(x, vals, color=c, linewidth=1.5, label=f"p{p}")
        else:
            ax1.fill_between(x, vals, np.percentile(paths_arr, 100-p, axis=0),
                             alpha=a, color=c)

    ax1.set_xlabel("Trade #")
    ax1.set_ylabel("Equity ($)")
    ax1.set_title("Monte Carlo Equity Paths")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Max drawdown distribution
    max_dds = mc_results.get("max_drawdowns", [])
    if max_dds:
        ax2.hist(max_dds, bins=50, color="#F44336", alpha=0.7, edgecolor="black")
        ax2.axvline(x=np.percentile(max_dds, 95), color="black", linestyle="--",
                    label=f"95th pctl: {np.percentile(max_dds, 95):.1f}%")
        ax2.set_xlabel("Max Drawdown (%)")
        ax2.set_ylabel("Frequency")
        ax2.set_title("Max Drawdown Distribution")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return filepath
