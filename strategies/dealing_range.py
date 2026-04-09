"""DRT Model 2026: Dealing Range Theory with session liquidity + FVGs."""

from __future__ import annotations
from backtester.strategies.base import Strategy, Bar, Position, Order, Side


class DealingRange(Strategy):
    name = "dealing_range"
    version = "V5"

    def __init__(self, **params):
        defaults = {
            "sl_atr_buffer": 0.1,
            "tp_mode": "2R",  # "2R", "3R", "50drt", "full_range"
            "max_daily_trades": 2,
            "require_killzone": True,
            "require_midnight_sweep": True,
            "require_session_sweep": True,
        }
        self.p = {**defaults, **params}

    def default_params(self) -> dict:
        return self.p.copy()

    def required_indicators(self) -> list[dict]:
        return [
            {"name": "atr", "type": "atr", "params": {"length": 14}},
            {"name": "htf_data", "type": "multi_tf_bias", "params": {}},
        ]

    def warmup_bars(self) -> int:
        return 300

    def on_bar(self, bar: Bar, positions: list[Position], risk_context: dict) -> list[Order]:
        orders = []
        ind = bar.indicators
        atr_val = ind.get("atr_14", ind.get("atr", 0))
        if atr_val == 0:
            return orders

        if risk_context.get("daily_trades", 0) >= self.p["max_daily_trades"]:
            return orders

        # HTF bias
        daily_bias = ind.get("htf_data_daily_bias", ind.get("daily_bias", 0))
        weekly_bias = ind.get("htf_data_weekly_bias", ind.get("weekly_bias", 0))
        daily_25drt = ind.get("htf_data_daily_25drt", ind.get("daily_25drt", 0))
        daily_75drt = ind.get("htf_data_daily_75drt", ind.get("daily_75drt", 0))
        daily_50eq = ind.get("htf_data_daily_50eq", ind.get("daily_50eq", 0))

        # Killzone filter
        if self.p["require_killzone"]:
            kz = ind.get("killzone")
            if not kz or kz == "None":
                return orders

        # Midnight sweep filter
        if self.p["require_midnight_sweep"]:
            swept_below = ind.get("swept_below_midnight", False)
            swept_above = ind.get("swept_above_midnight", False)
        else:
            swept_below = True
            swept_above = True

        # Session sweep
        sweep_low = ind.get("sweep_low", False) or ind.get("sweep_prev_low", False)
        sweep_high = ind.get("sweep_high", False) or ind.get("sweep_prev_high", False)

        if positions:
            return orders

        # LONG: discount zone + bullish bias + sellside swept
        if (daily_bias >= 1 and daily_25drt > 0
                and bar.close <= daily_25drt
                and bar.is_bullish and bar.close > bar.open
                and swept_below
                and (sweep_low or not self.p["require_session_sweep"])):
            sl = daily_25drt - atr_val * self.p["sl_atr_buffer"] - (daily_25drt - ind.get("htf_data_daily_low", bar.low) if ind.get("htf_data_daily_low") else atr_val)
            sl = min(sl, bar.low - atr_val * 0.5)
            r_unit = bar.close - sl
            if r_unit > 0:
                tp = self._calc_tp(bar.close, r_unit, daily_50eq, daily_75drt, "long")
                orders.append(Order(side=Side.LONG, qty=0.01, sl=sl,
                                    tp_levels=[(tp, 1.0)], label="drt_L_25"))

        # SHORT: premium zone + bearish bias + buyside swept
        if (daily_bias <= -1 and daily_75drt > 0
                and bar.close >= daily_75drt
                and bar.is_bearish and bar.close < bar.open
                and swept_above
                and (sweep_high or not self.p["require_session_sweep"])):
            sl = daily_75drt + atr_val * self.p["sl_atr_buffer"] + (ind.get("htf_data_daily_high", bar.high) - daily_75drt if ind.get("htf_data_daily_high") else atr_val)
            sl = max(sl, bar.high + atr_val * 0.5)
            r_unit = sl - bar.close
            if r_unit > 0:
                tp = self._calc_tp(bar.close, r_unit, daily_50eq, daily_25drt, "short")
                orders.append(Order(side=Side.SHORT, qty=0.01, sl=sl,
                                    tp_levels=[(tp, 1.0)], label="drt_S_75"))

        return orders

    def _calc_tp(self, entry: float, r_unit: float,
                 eq50: float, target_drt: float, side: str) -> float:
        if self.p["tp_mode"] == "2R":
            return entry + 2 * r_unit if side == "long" else entry - 2 * r_unit
        elif self.p["tp_mode"] == "3R":
            return entry + 3 * r_unit if side == "long" else entry - 3 * r_unit
        elif self.p["tp_mode"] == "50drt" and eq50 > 0:
            return eq50
        else:
            return entry + 2 * r_unit if side == "long" else entry - 2 * r_unit
