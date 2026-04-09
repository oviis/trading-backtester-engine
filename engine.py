"""
Core backtesting engine: bar-by-bar loop with order execution,
SL/TP/trail handling, pyramiding, and cost modeling.

Architecture: Vectorized indicator pre-computation + event-driven execution.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from copy import deepcopy
from backtester.strategies.base import (
    Strategy, Bar, Position, Order, Side, OrderType,
    TradeRecord, EquityPoint, BacktestResult,
)
from backtester.costs.transaction import ForexCostModel, EquityCostModel, CostBreakdown
from backtester.risk.position_sizer import PositionSizer
from backtester.risk.pyramiding import PyramidManager
from backtester.risk.risk_manager import RiskManager, RiskState

# Indicator registry
from backtester.indicators import ema as ema_mod
from backtester.indicators import atr as atr_mod
from backtester.indicators import adx as adx_mod
from backtester.indicators import rsi as rsi_mod
from backtester.indicators import macd as macd_mod
from backtester.indicators import bollinger as bb_mod
from backtester.indicators import keltner as kc_mod
from backtester.indicators import squeeze as sq_mod
from backtester.indicators import vwap as vwap_mod
from backtester.indicators import session as session_mod
from backtester.indicators import volume_profile as vp_mod
from backtester.indicators import sweep as sweep_mod
from backtester.indicators import fvg as fvg_mod
from backtester.indicators import order_flow as of_mod
from backtester.indicators import htf as htf_mod
from backtester.data.resampler import resample_ohlcv, compute_htf_indicator


INDICATOR_REGISTRY = {
    "ema": lambda df, p: ema_mod.ema(df[p.get("source", "close")] if p.get("source", "close") in df.columns
                                     else (df["high"]+df["low"])/2 if p.get("source") == "hl2"
                                     else df["close"], p["length"]),
    "sma": lambda df, p: ema_mod.sma(df[p.get("source", "close")], p["length"]),
    "atr": lambda df, p: atr_mod.atr(df, p.get("length", 14)),
    "natr": lambda df, p: atr_mod.natr(df, p.get("length", 14)),
    "adx": lambda df, p: adx_mod.adx(df, p.get("length", 14)),
    "rsi": lambda df, p: rsi_mod.rsi(df[p.get("source", "close")], p.get("length", 14)),
    "macd": lambda df, p: macd_mod.macd(df[p.get("source", "close")],
                                         p.get("fast", 12), p.get("slow", 26), p.get("signal", 9)),
    "bollinger": lambda df, p: bb_mod.bollinger_bands(df[p.get("source", "close")],
                                                       p.get("length", 20), p.get("mult", 2.0)),
    "keltner": lambda df, p: kc_mod.keltner_channel(df, p.get("length", 20), p.get("mult", 1.5)),
    "squeeze": lambda df, p: sq_mod.squeeze(df),
    "vwap": lambda df, p: vwap_mod.vwap(df),
    "delta": lambda df, p: of_mod.delta_proxy(df),
    "cvd": lambda df, p: of_mod.cumulative_delta(df, p.get("lookback", 20)),
    "absorption": lambda df, p: of_mod.absorption(df),
    "imbalance": lambda df, p: of_mod.imbalance_detection(df),
    "divergence": lambda df, p: of_mod.order_flow_divergence(df),
    "htf_bias": lambda df, p: htf_mod.htf_bias(df, p.get("timeframe", "1D")),
    "multi_tf_bias": lambda df, p: htf_mod.multi_tf_bias(df),
}


class BacktestEngine:
    """
    Core backtesting engine.

    Processes bars sequentially:
    1. Pre-compute all indicators (vectorized, fast)
    2. For each bar:
       a. Check SL/TP/trail exits for all open positions
       b. Update trailing stops
       c. Call strategy.on_bar() for new orders
       d. Execute orders at next bar's open (no lookahead)
       e. Record equity + drawdown
    3. Force-close remaining positions at last bar
    4. Return BacktestResult with all metrics
    """

    def __init__(self, strategy: Strategy, bars: pd.DataFrame,
                 symbol: str = "", timeframe: str = "",
                 initial_capital: float = 100_000,
                 cost_model: ForexCostModel | EquityCostModel | None = None,
                 position_sizer: PositionSizer | None = None,
                 pyramid_manager: PyramidManager | None = None,
                 risk_manager: RiskManager | None = None,
                 is_forex: bool = True):
        self.strategy = strategy
        self.bars = bars.reset_index(drop=True)
        self.symbol = symbol
        self.timeframe = timeframe
        self.initial_capital = initial_capital
        self.is_forex = is_forex

        self.cost_model = cost_model or (ForexCostModel() if is_forex else EquityCostModel())
        self.position_sizer = position_sizer or PositionSizer()
        self.pyramid_manager = pyramid_manager or PyramidManager()
        self.risk_manager = risk_manager or RiskManager()

        # State
        self.equity = initial_capital
        self.cash = initial_capital
        self.positions: list[Position] = []
        self.closed_trades: list[TradeRecord] = []
        self.equity_curve: list[EquityPoint] = []
        self.pending_orders: list[Order] = []
        self.next_position_id = 1
        self.risk_state = RiskState(equity=initial_capital, peak_equity=initial_capital)

    def run(self) -> BacktestResult:
        """Execute the full backtest."""
        df = self._precompute_indicators()
        warmup = self.strategy.warmup_bars()
        n_bars = len(df)

        prev_date = None

        for i in range(n_bars):
            bar = self._make_bar(df, i)

            # Track new trading day for risk resets
            new_day = False
            if "date_est" in df.columns:
                current_date = df["date_est"].iloc[i]
                if current_date != prev_date:
                    new_day = True
                    prev_date = current_date

            if new_day:
                self.risk_state = self.risk_manager.update_state(
                    self.risk_state, self.equity, new_day=True
                )

            # 1. Execute pending orders from previous bar (fill at current open)
            if self.pending_orders:
                self._execute_pending_orders(bar)

            # 2. Check SL/TP/trail for all open positions
            self._check_exits(bar, df, i)

            # 3. Update trailing stops
            for pos in self.positions:
                new_trail = self.strategy.on_position_update(pos, bar)
                if new_trail is not None:
                    pos.trail_stop = new_trail

                # Also check pyramid manager trailing
                if self.pyramid_manager:
                    atr_val = bar.indicators.get("atr_14", bar.indicators.get("atr", 0))
                    pm_trail = self.pyramid_manager.compute_trail_stop(
                        pos, bar.close, atr_val
                    )
                    if pm_trail is not None:
                        if pos.trail_stop is None:
                            pos.trail_stop = pm_trail
                        elif pos.side == Side.LONG and pm_trail > pos.trail_stop:
                            pos.trail_stop = pm_trail
                        elif pos.side == Side.SHORT and pm_trail < pos.trail_stop:
                            pos.trail_stop = pm_trail

            # 4. Update unrealized PnL and equity
            self._update_equity(bar)

            # 5. Record equity curve point
            self.equity_curve.append(EquityPoint(
                bar_index=i,
                timestamp=str(bar.timestamp),
                equity=self.equity,
                cash=self.cash,
                drawdown_pct=self.risk_state.current_drawdown_pct,
                open_positions=len(self.positions),
            ))

            # 6. Skip strategy logic during warmup
            if i < warmup:
                continue

            # 7. Build risk context for strategy
            risk_context = self._build_risk_context(bar, df, i)

            # 8. Call strategy
            orders = self.strategy.on_bar(bar, list(self.positions), risk_context)

            # 9. Queue orders for next bar execution (prevent lookahead)
            if orders:
                self.pending_orders.extend(orders)

        # Force close remaining positions at last bar
        if self.positions:
            last_bar = self._make_bar(df, n_bars - 1)
            for pos in list(self.positions):
                self._close_position(pos, last_bar.close, n_bars - 1,
                                     str(last_bar.timestamp), "end_of_data")

        return BacktestResult(
            strategy_name=self.strategy.name,
            strategy_version=self.strategy.version,
            symbol=self.symbol,
            timeframe=self.timeframe,
            start_date=str(df["timestamp"].iloc[0]),
            end_date=str(df["timestamp"].iloc[-1]),
            initial_capital=self.initial_capital,
            final_equity=self.equity,
            params=self.strategy.default_params(),
            trades=self.closed_trades,
            equity_curve=self.equity_curve,
        )

    def _precompute_indicators(self) -> pd.DataFrame:
        """Pre-compute all indicators declared by the strategy."""
        df = self.bars.copy()

        # Always add session info for FOREX
        if self.is_forex:
            df = session_mod.detect_sessions(df)
            df = session_mod.session_high_low(df)
            df = session_mod.midnight_sweep(df)

        # Always compute base ATR
        df["atr_14"] = atr_mod.atr(df, 14)
        df["daily_range"] = atr_mod.daily_range(df)
        df["avg_daily_range"] = atr_mod.avg_daily_range(df)

        # Compute strategy-declared indicators
        for spec in self.strategy.required_indicators():
            name = spec["name"]
            ind_type = spec["type"]
            params = spec.get("params", {})
            htf_tf = spec.get("timeframe", None)

            if ind_type not in INDICATOR_REGISTRY:
                continue

            if htf_tf:
                # Compute on HTF then map back
                htf_df = resample_ohlcv(df, htf_tf)
                result = INDICATOR_REGISTRY[ind_type](htf_df, params)
                if isinstance(result, pd.Series):
                    df[name] = compute_htf_indicator(df, htf_df, result, lag_bars=1)
                elif isinstance(result, dict):
                    for key, series in result.items():
                        col_name = f"{name}_{key}" if key != name else name
                        df[col_name] = compute_htf_indicator(df, htf_df, series, lag_bars=1)
            else:
                result = INDICATOR_REGISTRY[ind_type](df, params)
                if isinstance(result, pd.Series):
                    df[name] = result
                elif isinstance(result, dict):
                    for key, series in result.items():
                        col_name = f"{name}_{key}" if key != name else name
                        df[col_name] = series
                elif isinstance(result, np.ndarray):
                    df[name] = result

        return df

    def _make_bar(self, df: pd.DataFrame, i: int) -> Bar:
        """Create a Bar object from DataFrame row with all indicator values."""
        row = df.iloc[i]
        indicators = {}
        skip_cols = {"timestamp", "open", "high", "low", "close", "volume",
                     "date_est", "new_trading_day"}
        for col in df.columns:
            if col not in skip_cols:
                val = row[col]
                if isinstance(val, (int, float, np.integer, np.floating)):
                    indicators[col] = float(val) if not np.isnan(val) else 0.0
                else:
                    indicators[col] = val

        return Bar(
            index=i,
            timestamp=str(row["timestamp"]),
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=float(row.get("volume", 0)),
            indicators=indicators,
        )

    def _check_exits(self, bar: Bar, df: pd.DataFrame, bar_idx: int):
        """Check SL/TP/trail hits for all open positions."""
        for pos in list(self.positions):
            exit_price = None
            exit_reason = ""

            if pos.side == Side.LONG:
                # SL hit (use bar low)
                if bar.low <= pos.sl:
                    exit_price = pos.sl
                    exit_reason = "sl"
                # Trail stop hit
                elif pos.trail_stop and bar.low <= pos.trail_stop:
                    exit_price = pos.trail_stop
                    exit_reason = "trail"
                # Scale-out TP levels
                elif pos.tp_levels:
                    for tp_price, tp_frac in pos.tp_levels:
                        if bar.high >= tp_price:
                            # Partial close
                            close_qty = pos.qty_initial * tp_frac
                            if close_qty >= pos.qty:
                                close_qty = pos.qty
                            self._partial_close(pos, tp_price, close_qty,
                                                bar_idx, bar.timestamp, "tp")
                    if pos.qty <= 0.001:
                        self.positions.remove(pos)
                    continue

            elif pos.side == Side.SHORT:
                if bar.high >= pos.sl:
                    exit_price = pos.sl
                    exit_reason = "sl"
                elif pos.trail_stop and bar.high >= pos.trail_stop:
                    exit_price = pos.trail_stop
                    exit_reason = "trail"
                elif pos.tp_levels:
                    for tp_price, tp_frac in pos.tp_levels:
                        if bar.low <= tp_price:
                            close_qty = pos.qty_initial * tp_frac
                            if close_qty >= pos.qty:
                                close_qty = pos.qty
                            self._partial_close(pos, tp_price, close_qty,
                                                bar_idx, bar.timestamp, "tp")
                    if pos.qty <= 0.001:
                        self.positions.remove(pos)
                    continue

            if exit_price is not None:
                self._close_position(pos, exit_price, bar_idx,
                                     bar.timestamp, exit_reason)

    def _execute_pending_orders(self, bar: Bar):
        """Execute queued orders at the current bar's open."""
        orders = self.pending_orders
        self.pending_orders = []

        for order in orders:
            if order.is_exit:
                # Find position to close
                for pos in list(self.positions):
                    if order.exit_position_id and pos.id != order.exit_position_id:
                        continue
                    if pos.side != order.side:  # exit is opposite side
                        self._close_position(pos, bar.open, bar.index,
                                             bar.timestamp, "signal")
                        break
                continue

            # Entry order - check risk
            allowed, reason = self.risk_manager.check_entry_allowed(
                self.risk_state, self.symbol, order.side.value
            )
            if not allowed:
                continue

            # Check max positions
            same_side = [p for p in self.positions if p.side == order.side]
            if len(same_side) >= self.strategy.max_positions():
                continue

            # Calculate fill price with costs
            atr_val = bar.indicators.get("atr_14", bar.indicators.get("atr", 0))
            is_buy = order.side == Side.LONG

            if isinstance(self.cost_model, ForexCostModel):
                fill_price = self.cost_model.adjusted_fill_price(
                    self.symbol, bar.open, is_buy, atr_val
                )
            else:
                fill_price = self.cost_model.adjusted_fill_price(
                    bar.open, is_buy
                )

            # Position sizing
            sl_price = order.sl if order.sl else (
                bar.open - 2 * atr_val if is_buy else bar.open + 2 * atr_val
            )
            size_mult = self.risk_manager.get_size_multiplier(self.risk_state)

            size_result = self.position_sizer.calculate(
                equity=self.equity,
                entry_price=fill_price,
                sl_price=sl_price,
                atr=atr_val,
                daily_range=bar.indicators.get("daily_range", 0),
                avg_daily_range=bar.indicators.get("avg_daily_range", 0),
                session=str(bar.indicators.get("session", "")),
            )

            qty = size_result.qty * size_mult
            if qty <= 0:
                continue

            # Create position
            tp_levels = order.tp_levels if order.tp_levels else []
            pos = Position(
                id=self.next_position_id,
                side=order.side,
                entry_price=fill_price,
                entry_bar=bar.index,
                entry_time=bar.timestamp,
                qty=qty,
                qty_initial=qty,
                sl=sl_price,
                tp_levels=tp_levels,
                label=order.label,
                r_unit=size_result.r_unit,
            )
            self.next_position_id += 1
            self.positions.append(pos)

            # Update risk state
            self.risk_state.open_position_symbols.append(self.symbol)

    def _close_position(self, pos: Position, exit_price: float,
                        bar_idx: int, timestamp: str, reason: str):
        """Fully close a position and record the trade."""
        atr_val = 0.0  # approximate
        if isinstance(self.cost_model, ForexCostModel):
            is_buy = pos.side == Side.SHORT  # closing a short = buying
            exit_fill = self.cost_model.adjusted_fill_price(
                self.symbol, exit_price, is_buy, atr_val
            )
            costs = self.cost_model.calculate(self.symbol, exit_price, pos.qty, atr_val)
        else:
            is_buy = pos.side == Side.SHORT
            exit_fill = self.cost_model.adjusted_fill_price(exit_price, is_buy)
            costs = self.cost_model.calculate(exit_price, pos.qty)

        # PnL
        if pos.side == Side.LONG:
            raw_pnl = (exit_fill - pos.entry_price) * pos.qty
        else:
            raw_pnl = (pos.entry_price - exit_fill) * pos.qty

        # For forex, convert to account currency
        if self.is_forex:
            raw_pnl *= 100_000  # lot size

        net_pnl = raw_pnl - costs.total
        pnl_pct = net_pnl / self.equity * 100 if self.equity > 0 else 0
        r_multiple = net_pnl / (pos.r_unit * pos.qty_initial * (100_000 if self.is_forex else 1)) if pos.r_unit > 0 else 0

        trade = TradeRecord(
            id=pos.id,
            entry_time=pos.entry_time,
            exit_time=timestamp,
            side=pos.side.value,
            entry_price=pos.entry_price,
            exit_price=exit_fill,
            qty=pos.qty,
            pnl=net_pnl,
            pnl_pct=pnl_pct,
            r_multiple=r_multiple,
            bars_held=bar_idx - pos.entry_bar,
            exit_reason=reason,
            label=pos.label,
            add_count=pos.add_count,
            commission=costs.commission,
            slippage=costs.slippage,
            spread_cost=costs.spread_cost,
        )
        self.closed_trades.append(trade)

        # Update equity
        self.cash += net_pnl
        self.equity = self.cash + self._unrealized_pnl()

        # Update risk state
        self.risk_state = self.risk_manager.update_state(
            self.risk_state, self.equity, trade_pnl=net_pnl
        )
        if self.symbol in self.risk_state.open_position_symbols:
            self.risk_state.open_position_symbols.remove(self.symbol)

        # Remove position
        if pos in self.positions:
            self.positions.remove(pos)

    def _partial_close(self, pos: Position, exit_price: float, close_qty: float,
                       bar_idx: int, timestamp: str, reason: str):
        """Partially close a position (scale-out)."""
        if close_qty <= 0:
            return

        original_qty = pos.qty
        close_qty = min(close_qty, pos.qty)

        # Record partial trade
        if pos.side == Side.LONG:
            raw_pnl = (exit_price - pos.entry_price) * close_qty
        else:
            raw_pnl = (pos.entry_price - exit_price) * close_qty

        if self.is_forex:
            raw_pnl *= 100_000

        costs = CostBreakdown()  # minimal costs for partial
        net_pnl = raw_pnl - costs.total

        r_multiple = 0.0
        if pos.r_unit > 0:
            r_multiple = net_pnl / (pos.r_unit * close_qty * (100_000 if self.is_forex else 1))

        trade = TradeRecord(
            id=pos.id,
            entry_time=pos.entry_time,
            exit_time=timestamp,
            side=pos.side.value,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            qty=close_qty,
            pnl=net_pnl,
            pnl_pct=net_pnl / self.equity * 100 if self.equity > 0 else 0,
            r_multiple=r_multiple,
            bars_held=bar_idx - pos.entry_bar,
            exit_reason=reason,
            label=pos.label,
        )
        self.closed_trades.append(trade)

        # Update
        pos.qty -= close_qty
        self.cash += net_pnl
        self.equity = self.cash + self._unrealized_pnl()

        # Remove filled TP level
        pos.tp_levels = [(p, f) for p, f in pos.tp_levels if p != exit_price]

    def _unrealized_pnl(self) -> float:
        """Calculate total unrealized PnL across all open positions."""
        total = 0.0
        for pos in self.positions:
            # Use last known price (approximate)
            total += pos.pnl_unrealized
        return total

    def _update_equity(self, bar: Bar):
        """Update unrealized PnL for all positions."""
        for pos in self.positions:
            if pos.side == Side.LONG:
                pnl = (bar.close - pos.entry_price) * pos.qty
            else:
                pnl = (pos.entry_price - bar.close) * pos.qty
            if self.is_forex:
                pnl *= 100_000
            pos.pnl_unrealized = pnl

        self.equity = self.cash + self._unrealized_pnl()
        self.risk_state = self.risk_manager.update_state(
            self.risk_state, self.equity
        )

    def _build_risk_context(self, bar: Bar, df: pd.DataFrame, i: int) -> dict:
        """Build risk context dict for strategy.on_bar()."""
        return {
            "equity": self.equity,
            "cash": self.cash,
            "daily_pnl": self.risk_state.daily_pnl,
            "daily_trades": self.risk_state.daily_trades,
            "consecutive_losses": self.risk_state.consecutive_losses,
            "current_drawdown_pct": self.risk_state.current_drawdown_pct,
            "session": bar.indicators.get("session", ""),
            "killzone": bar.indicators.get("killzone", None),
            "atr": bar.indicators.get("atr_14", 0),
            "daily_range": bar.indicators.get("daily_range", 0),
            "avg_daily_range": bar.indicators.get("avg_daily_range", 0),
            "session_range": bar.indicators.get("session_high", 0) - bar.indicators.get("session_low", 0)
                             if bar.indicators.get("session_high") and bar.indicators.get("session_low") else 0,
            "halted": self.risk_state.halted,
            "halt_reason": self.risk_state.halt_reason,
        }
