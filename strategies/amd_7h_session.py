"""AMD 7h 3-Session: sweep + breakout in 7am-3pm EST window."""

from __future__ import annotations
from backtester.strategies.base import Strategy, Bar, Position, Order, Side


class AMD7hSession(Strategy):
    name = "amd_7h_session"
    version = "V1"

    def __init__(self, **params):
        defaults = {
            "session_start": 7, "session_end": 15,
            "sweep_lookback": 5,
            "sl_atr_mult": 1.5,
            "tp_r": 2.0,
            "max_trades_per_session": 2,
            "adx_min": 20,
        }
        self.p = {**defaults, **params}

    def default_params(self) -> dict:
        return self.p.copy()

    def required_indicators(self) -> list[dict]:
        return [
            {"name": "atr", "type": "atr", "params": {"length": 14}},
            {"name": "adx_data", "type": "adx", "params": {"length": 14}},
            {"name": "ema_21", "type": "ema", "params": {"length": 21, "source": "close"}},
            {"name": "ema_50", "type": "ema", "params": {"length": 50, "source": "close"}},
        ]

    def on_bar(self, bar: Bar, positions: list[Position], risk_context: dict) -> list[Order]:
        orders = []
        ind = bar.indicators
        atr_val = ind.get("atr_14", ind.get("atr", 0))
        if atr_val == 0:
            return orders

        # Session filter
        hour = ind.get("hour_est", -1)
        if hour < self.p["session_start"] or hour >= self.p["session_end"]:
            return orders

        if risk_context.get("daily_trades", 0) >= self.p["max_trades_per_session"]:
            return orders

        adx_val = ind.get("adx_data_adx", ind.get("adx", 0))
        if adx_val < self.p["adx_min"]:
            return orders

        if positions:
            return orders

        # Sweep + reversal
        sweep_low = ind.get("sweep_low", False) or ind.get("sweep_prev_low", False)
        sweep_high = ind.get("sweep_high", False) or ind.get("sweep_prev_high", False)

        ema21 = ind.get("ema_21", 0)
        ema50 = ind.get("ema_50", 0)

        # LONG: sellside sweep + bullish reversal + above EMA
        if sweep_low and bar.is_bullish and bar.close > ema21:
            sl = bar.low - self.p["sl_atr_mult"] * atr_val
            r = bar.close - sl
            if r > 0:
                tp = bar.close + r * self.p["tp_r"]
                orders.append(Order(side=Side.LONG, qty=0.01, sl=sl,
                                    tp_levels=[(tp, 1.0)], label="amd_L_sweep"))

        # SHORT: buyside sweep + bearish reversal + below EMA
        if sweep_high and bar.is_bearish and bar.close < ema21:
            sl = bar.high + self.p["sl_atr_mult"] * atr_val
            r = sl - bar.close
            if r > 0:
                tp = bar.close - r * self.p["tp_r"]
                orders.append(Order(side=Side.SHORT, qty=0.01, sl=sl,
                                    tp_levels=[(tp, 1.0)], label="amd_S_sweep"))

        return orders
