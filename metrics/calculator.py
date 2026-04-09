"""Comprehensive metrics calculation from trade list and equity curve."""

from __future__ import annotations
import numpy as np
from backtester.strategies.base import BacktestResult, TradeRecord, EquityPoint
from backtester.config import TF_BARS_PER_YEAR_FOREX, TF_BARS_PER_YEAR


def compute_metrics(result: BacktestResult, is_forex: bool = True) -> dict:
    """
    Compute all backtest metrics from trades and equity curve.

    Returns comprehensive dict covering:
    - Core performance (PnL, profit factor)
    - Risk (drawdown, Calmar)
    - Returns (Sharpe, Sortino, annual)
    - Trade statistics (win rate, expectancy, R-multiples)
    - Streaks
    - SL/TP analysis
    - Pyramiding stats
    - Monthly breakdown
    """
    trades = result.trades
    equity = result.equity_curve
    capital = result.initial_capital

    if not trades:
        return _empty_metrics()

    # Split wins/losses
    pnls = [t.pnl for t in trades]
    wins = [t.pnl for t in trades if t.pnl > 0]
    losses = [t.pnl for t in trades if t.pnl <= 0]
    r_multiples = [t.r_multiple for t in trades]

    total_pnl = sum(pnls)
    gross_profit = sum(wins) if wins else 0
    gross_loss = abs(sum(losses)) if losses else 0

    # Core Performance
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    net_profit_pct = (result.final_equity - capital) / capital * 100

    # Win/Loss Stats
    win_rate = len(wins) / len(trades) if trades else 0
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    avg_win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
    expectancy = np.mean(pnls) if pnls else 0
    expectancy_r = np.mean(r_multiples) if r_multiples else 0

    # Drawdown from equity curve
    max_dd_pct = 0.0
    max_dd_duration = 0
    if equity:
        equities = [e.equity for e in equity]
        peak = equities[0]
        current_dd_bars = 0
        for e in equities:
            peak = max(peak, e)
            dd = (peak - e) / peak * 100 if peak > 0 else 0
            max_dd_pct = max(max_dd_pct, dd)
            if dd > 0:
                current_dd_bars += 1
                max_dd_duration = max(max_dd_duration, current_dd_bars)
            else:
                current_dd_bars = 0

    # Returns for Sharpe/Sortino
    bars_per_year = TF_BARS_PER_YEAR_FOREX.get(result.timeframe, 252) if is_forex \
        else TF_BARS_PER_YEAR.get(result.timeframe, 252)

    if len(equity) > 1:
        equity_vals = np.array([e.equity for e in equity])
        returns = np.diff(equity_vals) / equity_vals[:-1]
        returns = returns[~np.isnan(returns)]

        if len(returns) > 0 and np.std(returns) > 0:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(bars_per_year)
        else:
            sharpe = 0.0

        neg_returns = returns[returns < 0]
        if len(neg_returns) > 0 and np.std(neg_returns) > 0:
            sortino = np.mean(returns) / np.std(neg_returns) * np.sqrt(bars_per_year)
        else:
            sortino = sharpe

        equity_ratio = max(result.final_equity / capital, 0.001)  # floor to avoid complex numbers
        exponent = bars_per_year / max(len(equity), 1)
        annual_return = float((equity_ratio ** exponent - 1) * 100)
    else:
        sharpe = sortino = annual_return = 0.0

    calmar = abs(annual_return / max_dd_pct) if max_dd_pct > 0 else 0

    # Streaks
    max_consec_wins = _max_streak(trades, win=True)
    max_consec_losses = _max_streak(trades, win=False)

    # Bars held
    bars_held = [t.bars_held for t in trades]
    bars_held_winners = [t.bars_held for t in trades if t.pnl > 0]
    bars_held_losers = [t.bars_held for t in trades if t.pnl <= 0]

    # SL/TP analysis
    exit_reasons = {}
    exit_r = {}
    for t in trades:
        reason = t.exit_reason
        exit_reasons[reason] = exit_reasons.get(reason, 0) + 1
        if reason not in exit_r:
            exit_r[reason] = []
        exit_r[reason].append(t.r_multiple)

    avg_r_by_exit = {k: np.mean(v) for k, v in exit_r.items()}

    # Pyramiding
    add_counts = [t.add_count for t in trades]
    pyramid_trades = [t for t in trades if t.add_count > 0]

    # Monthly breakdown
    monthly = _monthly_breakdown(trades)

    # System Quality Number (Van Tharp)
    if len(r_multiples) > 0 and np.std(r_multiples) > 0:
        sqn = np.mean(r_multiples) / np.std(r_multiples) * np.sqrt(min(len(r_multiples), 100))
    else:
        sqn = 0.0

    return {
        # Core
        "total_pnl": round(total_pnl, 2),
        "net_profit_pct": round(net_profit_pct, 2),
        "profit_factor": round(profit_factor, 4),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),

        # Risk
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_duration_bars": max_dd_duration,
        "calmar_ratio": round(calmar, 4),

        # Returns
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(sortino, 4),
        "annual_return_pct": round(annual_return, 2),

        # Trade stats
        "total_trades": len(trades),
        "win_rate": round(win_rate, 4),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "avg_win_loss_ratio": round(avg_win_loss_ratio, 4),
        "expectancy": round(expectancy, 2),
        "expectancy_r": round(expectancy_r, 4),
        "largest_win": round(max(pnls), 2) if pnls else 0,
        "largest_loss": round(min(pnls), 2) if pnls else 0,
        "avg_r_multiple": round(np.mean(r_multiples), 4) if r_multiples else 0,

        # Bars held
        "avg_bars_held": round(np.mean(bars_held), 1) if bars_held else 0,
        "avg_bars_held_winners": round(np.mean(bars_held_winners), 1) if bars_held_winners else 0,
        "avg_bars_held_losers": round(np.mean(bars_held_losers), 1) if bars_held_losers else 0,

        # Streaks
        "max_consecutive_wins": max_consec_wins,
        "max_consecutive_losses": max_consec_losses,

        # SL/TP analysis
        "exit_reason_counts": exit_reasons,
        "avg_r_by_exit_type": {k: round(v, 4) for k, v in avg_r_by_exit.items()},

        # Pyramiding
        "max_pyramid_adds": max(add_counts) if add_counts else 0,
        "pyramid_trade_count": len(pyramid_trades),
        "pyramid_pnl": round(sum(t.pnl for t in pyramid_trades), 2),

        # Costs
        "total_commission": round(sum(t.commission for t in trades), 2),
        "total_slippage": round(sum(t.slippage for t in trades), 2),
        "total_spread_cost": round(sum(t.spread_cost for t in trades), 2),

        # Quality
        "sqn": round(sqn, 4),
        "monthly_returns": monthly,
    }


def _max_streak(trades: list[TradeRecord], win: bool) -> int:
    streak = 0
    max_s = 0
    for t in trades:
        if (win and t.pnl > 0) or (not win and t.pnl <= 0):
            streak += 1
            max_s = max(max_s, streak)
        else:
            streak = 0
    return max_s


def _monthly_breakdown(trades: list[TradeRecord]) -> list[dict]:
    months = {}
    for t in trades:
        try:
            month_key = t.exit_time[:7]  # "2025-03"
        except Exception:
            continue
        if month_key not in months:
            months[month_key] = {"month": month_key, "pnl": 0, "trades": 0, "wins": 0}
        months[month_key]["pnl"] += t.pnl
        months[month_key]["trades"] += 1
        if t.pnl > 0:
            months[month_key]["wins"] += 1

    result = []
    for m in sorted(months.values(), key=lambda x: x["month"]):
        m["pnl"] = round(m["pnl"], 2)
        m["win_rate"] = round(m["wins"] / m["trades"], 4) if m["trades"] > 0 else 0
        result.append(m)
    return result


def _empty_metrics() -> dict:
    return {
        "total_pnl": 0, "net_profit_pct": 0, "profit_factor": 0,
        "gross_profit": 0, "gross_loss": 0,
        "max_drawdown_pct": 0, "max_drawdown_duration_bars": 0, "calmar_ratio": 0,
        "sharpe_ratio": 0, "sortino_ratio": 0, "annual_return_pct": 0,
        "total_trades": 0, "win_rate": 0, "avg_win": 0, "avg_loss": 0,
        "avg_win_loss_ratio": 0, "expectancy": 0, "expectancy_r": 0,
        "largest_win": 0, "largest_loss": 0, "avg_r_multiple": 0,
        "avg_bars_held": 0, "avg_bars_held_winners": 0, "avg_bars_held_losers": 0,
        "max_consecutive_wins": 0, "max_consecutive_losses": 0,
        "exit_reason_counts": {}, "avg_r_by_exit_type": {},
        "max_pyramid_adds": 0, "pyramid_trade_count": 0, "pyramid_pnl": 0,
        "total_commission": 0, "total_slippage": 0, "total_spread_cost": 0,
        "sqn": 0, "monthly_returns": [],
    }
