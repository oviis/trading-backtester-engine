"""Ripster EMA Trend V5: dual HTF pullback on EMA clouds."""

from __future__ import annotations
import numpy as np
from backtester.strategies.base import Strategy, Bar, Position, Order, Side


class RipsterEmaTrend(Strategy):
    name = "ripster_ema_trend"
    version = "V5"

    def __init__(self, **params):
        defaults = {
            "ema1_fast": 8, "ema1_slow": 9,
            "ema3_fast": 34, "ema3_slow": 50,
            "adx_threshold": 25, "min_cloud_atr": 0.5,
            "htf1_ema_len": 21, "htf2_ema_len": 21,
            "sl_buffer_atr": 1.0, "swing_lookback": 20,
        }
        self.p = {**defaults, **params}

    def default_params(self) -> dict:
        return self.p.copy()

    def required_indicators(self) -> list[dict]:
        return [
            {"name": "atr", "type": "atr", "params": {"length": 14}},
            {"name": "adx_data", "type": "adx", "params": {"length": 14}},
            {"name": "ema1_f", "type": "ema", "params": {"length": self.p["ema1_fast"], "source": "hl2"}},
            {"name": "ema1_s", "type": "ema", "params": {"length": self.p["ema1_slow"], "source": "hl2"}},
            {"name": "ema3_f", "type": "ema", "params": {"length": self.p["ema3_fast"], "source": "hl2"}},
            {"name": "ema3_s", "type": "ema", "params": {"length": self.p["ema3_slow"], "source": "hl2"}},
            {"name": "htf1_ema", "type": "ema", "params": {"length": self.p["htf1_ema_len"]}, "timeframe": "15m"},
            {"name": "htf2_ema", "type": "ema", "params": {"length": self.p["htf2_ema_len"]}, "timeframe": "1H"},
        ]

    def on_bar(self, bar: Bar, positions: list[Position], risk_context: dict) -> list[Order]:
        orders = []
        ind = bar.indicators

        ema3_f = ind.get("ema3_f", 0)
        ema3_s = ind.get("ema3_s", 0)
        ema1_f = ind.get("ema1_f", 0)
        ema1_s = ind.get("ema1_s", 0)
        atr_val = ind.get("atr_14", ind.get("atr", 0))
        adx_val = ind.get("adx_data_adx", ind.get("adx", 0))
        htf1 = ind.get("htf1_ema", 0)
        htf2 = ind.get("htf2_ema", 0)

        if atr_val == 0:
            return orders

        # Cloud state
        cloud3_bull = ema3_f > ema3_s
        cloud_width = abs(ema3_f - ema3_s)
        cloud_ok = (cloud_width / atr_val) > self.p["min_cloud_atr"]
        adx_ok = adx_val > self.p["adx_threshold"]
        htf_ok = bar.close > htf1 and bar.close > htf2

        ema1_top = max(ema1_f, ema1_s)
        ema1_bot = min(ema1_f, ema1_s)
        ema3_bot = min(ema3_f, ema3_s)

        # LONG: pullback into EMA1 zone + bounce
        dip = bar.low <= ema1_top
        bounce = bar.is_bullish and bar.close > ema1_top

        if (cloud3_bull and adx_ok and cloud_ok and htf_ok
                and dip and bounce and not positions):
            sl = min(ema3_bot, bar.low) - self.p["sl_buffer_atr"] * atr_val
            orders.append(Order(side=Side.LONG, qty=0.01, sl=sl, label="ripster_L"))

        # SHORT: mirror for bearish
        cloud3_bear = ema3_f < ema3_s
        htf_bear = bar.close < htf1 and bar.close < htf2
        ema3_top = max(ema3_f, ema3_s)
        dip_s = bar.high >= ema1_bot
        bounce_s = bar.is_bearish and bar.close < ema1_bot

        if (cloud3_bear and adx_ok and cloud_ok and htf_bear
                and dip_s and bounce_s and not positions):
            sl = max(ema3_top, bar.high) + self.p["sl_buffer_atr"] * atr_val
            orders.append(Order(side=Side.SHORT, qty=0.01, sl=sl, label="ripster_S"))

        # EXIT: close below HTF1 or cloud flip
        for pos in positions:
            if pos.side == Side.LONG:
                if bar.close < htf1 or ema3_f < ema3_s:
                    orders.append(Order(side=Side.SHORT, qty=pos.qty, is_exit=True,
                                        exit_position_id=pos.id, label="exit_htf_break"))
            elif pos.side == Side.SHORT:
                if bar.close > htf1 or ema3_f > ema3_s:
                    orders.append(Order(side=Side.LONG, qty=pos.qty, is_exit=True,
                                        exit_position_id=pos.id, label="exit_htf_break"))

        return orders
