"""Footprint Reversals V3: volumized FVG + absorption + delta divergence."""

from __future__ import annotations
from backtester.strategies.base import Strategy, Bar, Position, Order, Side


class FootprintReversals(Strategy):
    name = "footprint_reversals"
    version = "V3"

    def __init__(self, **params):
        defaults = {
            "min_confluence": 5,
            "sl_atr_mult": 1.5,
            "tp_r": 2.0,
            "max_daily_trades": 2,
            "require_killzone": True,
        }
        self.p = {**defaults, **params}

    def default_params(self) -> dict:
        return self.p.copy()

    def required_indicators(self) -> list[dict]:
        return [
            {"name": "atr", "type": "atr", "params": {"length": 14}},
            {"name": "htf_data", "type": "multi_tf_bias", "params": {}},
            {"name": "cvd_data", "type": "cvd", "params": {"lookback": 20}},
            {"name": "absorption_data", "type": "absorption", "params": {}},
            {"name": "divergence_data", "type": "divergence", "params": {}},
            {"name": "ema_8", "type": "ema", "params": {"length": 8, "source": "hl2"}},
            {"name": "ema_21", "type": "ema", "params": {"length": 21, "source": "hl2"}},
        ]

    def warmup_bars(self) -> int:
        return 200

    def on_bar(self, bar: Bar, positions: list[Position], risk_context: dict) -> list[Order]:
        orders = []
        ind = bar.indicators
        atr_val = ind.get("atr_14", ind.get("atr", 0))
        if atr_val == 0:
            return orders

        if risk_context.get("daily_trades", 0) >= self.p["max_daily_trades"]:
            return orders

        if self.p["require_killzone"]:
            kz = ind.get("killzone")
            if not kz or kz == "None":
                return orders

        if positions:
            return orders

        # Confluence scoring (8 layers from RULES.md)
        bull_score = 0
        bear_score = 0

        # 1. HTF bias
        bias = ind.get("htf_data_combined_bias", ind.get("combined_bias", 0))
        if bias >= 1:
            bull_score += 1
        elif bias <= -1:
            bear_score += 1

        # 2. Midnight sweep
        if ind.get("swept_below_midnight", False):
            bull_score += 1
        if ind.get("swept_above_midnight", False):
            bear_score += 1

        # 3. Session sweep
        if ind.get("sweep_low", False) or ind.get("sweep_prev_low", False):
            bull_score += 1
        if ind.get("sweep_high", False) or ind.get("sweep_prev_high", False):
            bear_score += 1

        # 4. EMA cloud position
        ema8 = ind.get("ema_8", 0)
        ema21 = ind.get("ema_21", 0)
        if bar.close > ema8 and ema8 > ema21:
            bull_score += 1
        elif bar.close < ema8 and ema8 < ema21:
            bear_score += 1

        # 5. Delta divergence
        if ind.get("divergence_data_bull_divergence", ind.get("bull_divergence", False)):
            bull_score += 1
        if ind.get("divergence_data_bear_divergence", ind.get("bear_divergence", False)):
            bear_score += 1

        # 6. Absorption
        if ind.get("absorption_data_absorption_bull", ind.get("absorption_bull", False)):
            bull_score += 1
        if ind.get("absorption_data_absorption_bear", ind.get("absorption_bear", False)):
            bear_score += 1

        # 7. Bullish/bearish candle confirmation
        if bar.is_bullish and bar.body_ratio > 0.5:
            bull_score += 1
        if bar.is_bearish and bar.body_ratio > 0.5:
            bear_score += 1

        # LONG
        if bull_score >= self.p["min_confluence"]:
            sl = bar.low - self.p["sl_atr_mult"] * atr_val
            r = bar.close - sl
            if r > 0:
                tp = bar.close + r * self.p["tp_r"]
                orders.append(Order(side=Side.LONG, qty=0.01, sl=sl,
                                    tp_levels=[(tp, 1.0)], label=f"fp_L_{bull_score}"))

        # SHORT
        if bear_score >= self.p["min_confluence"]:
            sl = bar.high + self.p["sl_atr_mult"] * atr_val
            r = sl - bar.close
            if r > 0:
                tp = bar.close - r * self.p["tp_r"]
                orders.append(Order(side=Side.SHORT, qty=0.01, sl=sl,
                                    tp_levels=[(tp, 1.0)], label=f"fp_S_{bear_score}"))

        return orders
