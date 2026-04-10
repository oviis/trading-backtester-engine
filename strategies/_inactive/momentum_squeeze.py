"""Momentum Squeeze Breakout V2: energy compression -> expansion with 3-tranche exit."""

from __future__ import annotations
from backtester.strategies.base import Strategy, Bar, Position, Order, Side


class MomentumSqueeze(Strategy):
    name = "momentum_squeeze"
    version = "V2"

    def __init__(self, **params):
        defaults = {
            "squeeze_min_bars": 3,
            "don_length": 20,
            "rel_vol_min": 1.5,
            "rsi_low": 35, "rsi_high": 65,
            "tp1_r": 1.5, "tp1_frac": 0.4,
            "tp2_r": 3.0, "tp2_frac": 0.4,
            # trail remaining 0.2
            "sl_bars_back": 3, "sl_atr_buffer": 0.5,
            "require_killzone": True,
        }
        self.p = {**defaults, **params}

    def default_params(self) -> dict:
        return self.p.copy()

    def required_indicators(self) -> list[dict]:
        return [
            {"name": "atr", "type": "atr", "params": {"length": 14}},
            {"name": "squeeze_data", "type": "squeeze", "params": {}},
            {"name": "rsi_14", "type": "rsi", "params": {"length": 14}},
            {"name": "macd_data", "type": "macd", "params": {}},
            {"name": "htf_ema50", "type": "ema", "params": {"length": 50}, "timeframe": "1D"},
        ]

    def on_bar(self, bar: Bar, positions: list[Position], risk_context: dict) -> list[Order]:
        orders = []
        ind = bar.indicators
        atr_val = ind.get("atr_14", ind.get("atr", 0))
        if atr_val == 0:
            return orders

        if positions:
            return orders

        # Layer 0: Squeeze
        squeeze_bars = ind.get("squeeze_data_squeeze_bars", ind.get("squeeze_bars", 0))
        squeeze_ok = squeeze_bars >= self.p["squeeze_min_bars"]

        # Layer 1: HTF bias
        htf_ema = ind.get("htf_ema50", 0)
        layer1_bull = bar.close > htf_ema if htf_ema > 0 else False
        layer1_bear = bar.close < htf_ema if htf_ema > 0 else False

        # Layer 2: Compression confirmed
        layer2_bull = squeeze_ok and layer1_bull
        layer2_bear = squeeze_ok and layer1_bear

        # Layer 3: Momentum loading
        rsi_val = ind.get("rsi_14", 50)
        rsi_ok = self.p["rsi_low"] <= rsi_val <= self.p["rsi_high"]
        macd_hist = ind.get("macd_data_histogram", ind.get("histogram", 0))
        layer3_bull = rsi_ok and macd_hist > 0
        layer3_bear = rsi_ok and macd_hist < 0

        # Layer 4: Breakout (approximated with momentum + volume)
        rel_vol = ind.get("absorption_data_rel_volume", ind.get("rel_volume", 1.0))
        firing = ind.get("squeeze_data_firing", ind.get("firing", False))
        momentum = ind.get("squeeze_data_momentum", ind.get("momentum", 0))

        layer4_bull = (firing or momentum > 0) and (rel_vol >= self.p["rel_vol_min"] if isinstance(rel_vol, (int, float)) else False)
        layer4_bear = (firing or momentum < 0) and (rel_vol >= self.p["rel_vol_min"] if isinstance(rel_vol, (int, float)) else False)

        # Score
        bull_score = sum([layer2_bull, layer3_bull, layer4_bull])
        bear_score = sum([layer2_bear, layer3_bear, layer4_bear])

        # A+ entry: all layers pass
        if bull_score >= 3:
            sl = bar.low - self.p["sl_atr_buffer"] * atr_val
            r = bar.close - sl
            if r > 0:
                tp1 = bar.close + r * self.p["tp1_r"]
                tp2 = bar.close + r * self.p["tp2_r"]
                orders.append(Order(
                    side=Side.LONG, qty=0.01, sl=sl,
                    tp_levels=[(tp1, self.p["tp1_frac"]), (tp2, self.p["tp2_frac"])],
                    label="msq_L_A+"
                ))

        if bear_score >= 3:
            sl = bar.high + self.p["sl_atr_buffer"] * atr_val
            r = sl - bar.close
            if r > 0:
                tp1 = bar.close - r * self.p["tp1_r"]
                tp2 = bar.close - r * self.p["tp2_r"]
                orders.append(Order(
                    side=Side.SHORT, qty=0.01, sl=sl,
                    tp_levels=[(tp1, self.p["tp1_frac"]), (tp2, self.p["tp2_frac"])],
                    label="msq_S_A+"
                ))

        return orders
