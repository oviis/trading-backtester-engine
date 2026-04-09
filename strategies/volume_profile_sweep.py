"""
Volume Profile Sweep Strategy (PRIMARY FOREX STRATEGY)

Predicts where price will bounce on high volume nodes after sweeping
liquidity, trading with institutional direction.

Confluence layers:
1. Session Volume Profile (POC, VAH, VAL, HVN/LVN)
2. VWAP as dynamic support/resistance
3. Liquidity sweep detection (session H/L, prev session H/L)
4. Order flow divergence (price vs CVD)
5. Absorption at key levels
6. Imbalance detection (institutional aggression)
7. FVG confirmation
8. HTF bias (daily/weekly)
9. Killzone filter (London/NY sessions)
10. Currency futures correlation (DXY, JPYX, etc.)
"""

from __future__ import annotations
import numpy as np
from backtester.strategies.base import Strategy, Bar, Position, Order, Side, OrderType


class VolumeProfileSweep(Strategy):
    name = "volume_profile_sweep"
    version = "V1"

    def __init__(self, **params):
        defaults = {
            # Session VP
            "vp_num_levels": 50,
            "vp_va_pct": 0.70,
            # Sweep
            "sweep_min_wick_atr": 0.3,
            # Order flow
            "absorption_body_thresh": 0.25,
            "absorption_vol_thresh": 1.5,
            "cvd_lookback": 20,
            # Filters
            "adx_min": 20,
            "min_confluence_score": 5,      # out of 10 possible
            # Risk
            "sl_atr_mult": 1.5,
            "tp1_r": 1.5, "tp1_frac": 0.4,
            "tp2_r": 3.0, "tp2_frac": 0.3,
            # trail remaining 0.3
            "max_daily_trades": 2,
            "session_filter": True,         # only trade in killzones
        }
        self.p = {**defaults, **params}

    def default_params(self) -> dict:
        return self.p.copy()

    def required_indicators(self) -> list[dict]:
        return [
            {"name": "atr", "type": "atr", "params": {"length": 14}},
            {"name": "adx_data", "type": "adx", "params": {"length": 14}},
            {"name": "vwap_data", "type": "vwap", "params": {}},
            {"name": "cvd_data", "type": "cvd", "params": {"lookback": self.p["cvd_lookback"]}},
            {"name": "absorption_data", "type": "absorption", "params": {}},
            {"name": "imbalance_data", "type": "imbalance", "params": {}},
            {"name": "divergence_data", "type": "divergence", "params": {}},
            {"name": "htf_data", "type": "multi_tf_bias", "params": {}},
            {"name": "ema_21", "type": "ema", "params": {"length": 21, "source": "close"}},
            {"name": "ema_50", "type": "ema", "params": {"length": 50, "source": "close"}},
        ]

    def warmup_bars(self) -> int:
        return 300

    def max_positions(self) -> int:
        return 2

    def max_adds_per_position(self) -> int:
        return 3

    def on_bar(self, bar: Bar, positions: list[Position],
               risk_context: dict) -> list[Order]:
        orders = []
        ind = bar.indicators

        # Skip if halted
        if risk_context.get("halted"):
            return orders

        # Session filter: only trade in killzones
        if self.p["session_filter"]:
            kz = ind.get("killzone")
            if kz is None or kz == "None" or (not isinstance(kz, str)):
                return orders

        # Daily trade limit
        if risk_context.get("daily_trades", 0) >= self.p["max_daily_trades"]:
            return orders

        atr_val = ind.get("atr_14", ind.get("atr", 0))
        if atr_val == 0:
            return orders

        # --- CONFLUENCE SCORING ---
        bull_score = 0
        bear_score = 0

        # 1. HTF Bias (daily + weekly)
        combined_bias = ind.get("htf_data_combined_bias", ind.get("combined_bias", 0))
        if combined_bias >= 1:
            bull_score += 2
        elif combined_bias <= -1:
            bear_score += 2

        # 2. VWAP position
        vwap_val = ind.get("vwap_data_vwap", ind.get("vwap", 0))
        if vwap_val > 0:
            if bar.close > vwap_val:
                bull_score += 1
            elif bar.close < vwap_val:
                bear_score += 1

        # 3. Sweep detection
        sweep_low = ind.get("sweep_low", False)
        sweep_prev_low = ind.get("sweep_prev_low", False)
        sweep_high = ind.get("sweep_high", False)
        sweep_prev_high = ind.get("sweep_prev_high", False)

        if sweep_low or sweep_prev_low:
            bull_score += 2  # sellside swept = expect reversal up
        if sweep_high or sweep_prev_high:
            bear_score += 2  # buyside swept = expect reversal down

        # 4. Order flow divergence
        bull_div = ind.get("divergence_data_bull_divergence", ind.get("bull_divergence", False))
        bear_div = ind.get("divergence_data_bear_divergence", ind.get("bear_divergence", False))
        if bull_div:
            bull_score += 2
        if bear_div:
            bear_score += 2

        # 5. Absorption
        bull_abs = ind.get("absorption_data_absorption_bull", ind.get("absorption_bull", False))
        bear_abs = ind.get("absorption_data_absorption_bear", ind.get("absorption_bear", False))
        if bull_abs:
            bull_score += 1
        if bear_abs:
            bear_score += 1

        # 6. Imbalance
        bull_imb = ind.get("imbalance_data_bull_imbalance", ind.get("bull_imbalance", False))
        bear_imb = ind.get("imbalance_data_bear_imbalance", ind.get("bear_imbalance", False))
        if bull_imb:
            bull_score += 1
        if bear_imb:
            bear_score += 1

        # 7. Midnight sweep
        swept_below = ind.get("swept_below_midnight", False)
        swept_above = ind.get("swept_above_midnight", False)
        if swept_below and not swept_above:
            bull_score += 1  # swept below midnight first = bullish
        elif swept_above and not swept_below:
            bear_score += 1

        # 8. ADX filter (trend strength)
        adx_val = ind.get("adx_data_adx", ind.get("adx", 0))
        if adx_val < self.p["adx_min"]:
            bull_score -= 1
            bear_score -= 1

        min_score = self.p["min_confluence_score"]

        # --- LONG ENTRY ---
        if bull_score >= min_score and len([p for p in positions if p.side == Side.LONG]) == 0:
            # Confirm: bullish candle
            if bar.is_bullish and bar.body_ratio > 0.4:
                sl = bar.low - self.p["sl_atr_mult"] * atr_val
                r_unit = bar.close - sl
                if r_unit > 0:
                    tp1 = bar.close + r_unit * self.p["tp1_r"]
                    tp2 = bar.close + r_unit * self.p["tp2_r"]
                    orders.append(Order(
                        side=Side.LONG,
                        qty=0.01,
                        sl=sl,
                        tp_levels=[(tp1, self.p["tp1_frac"]), (tp2, self.p["tp2_frac"])],
                        label=f"VP_L_score{bull_score}",
                    ))

        # --- SHORT ENTRY ---
        if bear_score >= min_score and len([p for p in positions if p.side == Side.SHORT]) == 0:
            if bar.is_bearish and bar.body_ratio > 0.4:
                sl = bar.high + self.p["sl_atr_mult"] * atr_val
                r_unit = sl - bar.close
                if r_unit > 0:
                    tp1 = bar.close - r_unit * self.p["tp1_r"]
                    tp2 = bar.close - r_unit * self.p["tp2_r"]
                    orders.append(Order(
                        side=Side.SHORT,
                        qty=0.01,
                        sl=sl,
                        tp_levels=[(tp1, self.p["tp1_frac"]), (tp2, self.p["tp2_frac"])],
                        label=f"VP_S_score{bear_score}",
                    ))

        # --- EXIT SIGNALS for existing positions ---
        for pos in positions:
            # Exit if HTF bias flips against position
            if pos.side == Side.LONG and combined_bias <= -2:
                orders.append(Order(
                    side=Side.SHORT, qty=pos.qty, is_exit=True,
                    exit_position_id=pos.id, label="exit_bias_flip"
                ))
            elif pos.side == Side.SHORT and combined_bias >= 2:
                orders.append(Order(
                    side=Side.LONG, qty=pos.qty, is_exit=True,
                    exit_position_id=pos.id, label="exit_bias_flip"
                ))

        return orders

    def on_position_update(self, position: Position, bar: Bar) -> float | None:
        """Trailing stop using ATR after TP1 hit."""
        atr_val = bar.indicators.get("atr_14", bar.indicators.get("atr", 0))
        if atr_val == 0:
            return None

        # Only trail after TP1 (qty < 65% of initial)
        if position.qty / position.qty_initial > 0.65:
            return None

        trail_atr = 1.5

        if position.side == Side.LONG:
            new_trail = bar.close - trail_atr * atr_val
            if position.trail_stop is None or new_trail > position.trail_stop:
                return new_trail
        else:
            new_trail = bar.close + trail_atr * atr_val
            if position.trail_stop is None or new_trail < position.trail_stop:
                return new_trail

        return None
