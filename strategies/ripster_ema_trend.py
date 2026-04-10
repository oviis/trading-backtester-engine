"""
Ripster EMA Trend V10 — Backtester implementation.

V10 (Iteration 4 — Aggressive Loosening):
    Goal: 100+ trades/year. Stripped all tight filters that were blocking entries.
    Entry = 1H cloud direction + price retests 1H EMA34 within 1.0 ATR.
    Removed: gates system, ADX gating, LTF confluence, 4H bias, cloud_width filter.
    Exit = HTF cloud flip only (removed EMA50 break exit — too aggressive).
    Indicators kept declared for future use but not gating entry.

Synced from live strategy: trading/strategies/ripster_ema_trend/
Date: 2026-04-10
"""

from __future__ import annotations
from backtester.strategies.base import Strategy, Bar, Position, Order, Side


class RipsterEmaTrend(Strategy):
    name = "ripster_ema_trend"
    version = "V10"

    def __init__(self, **params):
        defaults = {
            # LTF EMA clouds (kept for reference, not used in entry)
            "ema1_fast": 8, "ema1_slow": 9,
            "ema3_fast": 34, "ema3_slow": 50,
            # HTF: 1H EMA 34/50 cloud (primary trigger)
            "htf_cloud_fast": 34, "htf_cloud_slow": 50,
            # Bias: 4H EMA 21 (kept for reference, not used in entry)
            "htf_bias_len": 21,
            # ADX (kept for reference, not used in entry)
            "adx_threshold": 14, "adx_len": 14,
            "min_cloud_atr": 0.15,
            "slope_bars": 5, "slope_thresh": 0.3,
            # Retest proximity — widened to 1.0 ATR for more entry opportunities
            "retest_atr_buffer": 1.0,
            # Risk — widened SL buffer and max risk
            "sl_buffer_atr": 0.5,
            "tp1_r_mult": 1.5, "tp2_r_mult": 3.0,
            "max_risk_pct": 8.0,
            # Allow more concurrent positions
            "max_positions": 10,
        }
        self.p = {**defaults, **params}
        # Persistent state for HTF cloud tracking (previous bar values)
        self._prev_htf_cloud_bull = None

    def default_params(self) -> dict:
        return self.p.copy()

    def max_positions(self) -> int:
        return self.p["max_positions"]

    def warmup_bars(self) -> int:
        return 100

    def required_indicators(self) -> list[dict]:
        return [
            {"name": "atr", "type": "atr", "params": {"length": 14}},
            # ADX kept for reference / future use
            {"name": "adx_data", "type": "adx", "params": {"length": self.p["adx_len"]}},
            # LTF EMA clouds (kept for reference / future use)
            {"name": "ema1_f", "type": "ema", "params": {"length": self.p["ema1_fast"], "source": "hl2"}},
            {"name": "ema1_s", "type": "ema", "params": {"length": self.p["ema1_slow"], "source": "hl2"}},
            {"name": "ema3_f", "type": "ema", "params": {"length": self.p["ema3_fast"], "source": "hl2"}},
            {"name": "ema3_s", "type": "ema", "params": {"length": self.p["ema3_slow"], "source": "hl2"}},
            # HTF: 1H EMA 34/50 cloud (primary trigger)
            {"name": "htf_ema34", "type": "ema",
             "params": {"length": self.p["htf_cloud_fast"]}, "timeframe": "1H"},
            {"name": "htf_ema50", "type": "ema",
             "params": {"length": self.p["htf_cloud_slow"]}, "timeframe": "1H"},
            # Bias: 4H EMA 21 (kept for reference / future use)
            {"name": "htf_bias_ema", "type": "ema",
             "params": {"length": self.p["htf_bias_len"]}, "timeframe": "4H"},
        ]

    def on_bar(self, bar: Bar, positions: list[Position],
               risk_context: dict) -> list[Order]:
        orders = []
        ind = bar.indicators

        # ── Indicators ──
        atr_val = ind.get("atr_14", ind.get("atr", 0))
        htf_ema34 = ind.get("htf_ema34", 0)
        htf_ema50 = ind.get("htf_ema50", 0)

        if atr_val == 0 or htf_ema34 == 0 or htf_ema50 == 0:
            self._update_prev(htf_ema34, htf_ema50)
            return orders

        # ── HTF Cloud State (only filter used for entry) ──
        htf_cloud_bull = htf_ema34 > htf_ema50
        htf_cloud_bear = htf_ema34 < htf_ema50

        # ── HTF EMA 34 Retest (PRIMARY ENTRY TRIGGER) ──
        # Price within 1.0 ATR of EMA34 counts as a retest
        retest_zone = atr_val * self.p["retest_atr_buffer"]

        htf_retest_long = (
            bar.low <= htf_ema34 + retest_zone
            and bar.close > htf_ema34
            and htf_cloud_bull
        )
        htf_retest_short = (
            bar.high >= htf_ema34 - retest_zone
            and bar.close < htf_ema34
            and htf_cloud_bear
        )

        # ── Risk Calculation ──
        sl_long = htf_ema50 - atr_val * self.p["sl_buffer_atr"]
        sl_short = htf_ema50 + atr_val * self.p["sl_buffer_atr"]
        risk_long = bar.close - sl_long
        risk_short = sl_short - bar.close
        risk_pct_long = (risk_long / bar.close * 100) if bar.close > 0 else 0
        risk_pct_short = (risk_short / bar.close * 100) if bar.close > 0 else 0
        risk_ok_long = 0 < risk_pct_long <= self.p["max_risk_pct"]
        risk_ok_short = 0 < risk_pct_short <= self.p["max_risk_pct"]

        # ── ENTRY ──
        # V10: simplified — cloud direction + retest only, no gates/ADX/LTF/4H bias
        max_pos = self.p["max_positions"]
        can_enter = len(positions) < max_pos

        if htf_retest_long and risk_ok_long and can_enter:
            tp1 = bar.close + risk_long * self.p["tp1_r_mult"]
            tp2 = bar.close + risk_long * self.p["tp2_r_mult"]
            orders.append(Order(
                side=Side.LONG, qty=0.02, sl=sl_long,
                tp_levels=[(tp1, 0.5), (tp2, 0.5)],
                label="ripster_L_htf34_retest",
            ))

        if htf_retest_short and risk_ok_short and can_enter:
            tp1 = bar.close - risk_short * self.p["tp1_r_mult"]
            tp2 = bar.close - risk_short * self.p["tp2_r_mult"]
            orders.append(Order(
                side=Side.SHORT, qty=0.02, sl=sl_short,
                tp_levels=[(tp1, 0.5), (tp2, 0.5)],
                label="ripster_S_htf34_retest",
            ))

        # ── EXIT: HTF cloud flip only ──
        # V10: removed EMA50 break exit (was closing positions prematurely)
        prev_htf_bull = self._prev_htf_cloud_bull

        for pos in positions:
            if pos.side == Side.LONG:
                # HTF cloud flipped bearish
                if htf_cloud_bear and (prev_htf_bull is True):
                    orders.append(Order(
                        side=Side.SHORT, qty=pos.qty, is_exit=True,
                        exit_position_id=pos.id,
                        label="exit_htf_flip",
                    ))

            elif pos.side == Side.SHORT:
                # HTF cloud flipped bullish
                if htf_cloud_bull and (prev_htf_bull is False):
                    orders.append(Order(
                        side=Side.LONG, qty=pos.qty, is_exit=True,
                        exit_position_id=pos.id,
                        label="exit_htf_flip",
                    ))

        # ── Update previous bar state ──
        self._update_prev(htf_ema34, htf_ema50)

        return orders

    def _update_prev(self, htf_ema34, htf_ema50):
        self._prev_htf_cloud_bull = htf_ema34 > htf_ema50 if htf_ema34 and htf_ema50 else None
