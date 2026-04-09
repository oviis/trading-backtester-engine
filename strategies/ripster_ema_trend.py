"""
Ripster EMA Trend V9 — Backtester implementation.

V9: 1H EMA 34/50 cloud as PRIMARY entry trigger, 4H EMA 21 for overall bias.
    LTF EMA clouds are confluence only (not in entry conditions).
    Entry = price retests 1H EMA 34, confirmed by LTF structure.
    Close below 1H EMA 50 = CLOSE ALL.

Synced from live strategy: trading/strategies/ripster_ema_trend/
Date: 2026-04-09
"""

from __future__ import annotations
from backtester.strategies.base import Strategy, Bar, Position, Order, Side


class RipsterEmaTrend(Strategy):
    name = "ripster_ema_trend"
    version = "V9"

    def __init__(self, **params):
        defaults = {
            # LTF EMA clouds (confluence only in V9)
            "ema1_fast": 8, "ema1_slow": 9,
            "ema3_fast": 34, "ema3_slow": 50,
            # HTF: 1H EMA 34/50 cloud (primary trigger)
            "htf_cloud_fast": 34, "htf_cloud_slow": 50,
            # Bias: 4H EMA 21
            "htf_bias_len": 21,
            # Filters
            "adx_threshold": 25, "adx_len": 14,
            "min_cloud_atr": 0.5,
            "slope_bars": 5, "slope_thresh": 0.3,
            # Risk
            "sl_buffer_atr": 0.3,
            "tp1_r_mult": 1.5, "tp2_r_mult": 3.0,
            "max_risk_pct": 4.0,
        }
        self.p = {**defaults, **params}
        # Persistent state for HTF cloud tracking (previous bar values)
        self._prev_htf_cloud_bull = None
        self._prev_htf_ema50 = None
        self._prev_close = None

    def default_params(self) -> dict:
        return self.p.copy()

    def warmup_bars(self) -> int:
        return 100

    def required_indicators(self) -> list[dict]:
        return [
            {"name": "atr", "type": "atr", "params": {"length": 14}},
            {"name": "adx_data", "type": "adx", "params": {"length": self.p["adx_len"]}},
            # LTF EMA clouds (confluence)
            {"name": "ema1_f", "type": "ema", "params": {"length": self.p["ema1_fast"], "source": "hl2"}},
            {"name": "ema1_s", "type": "ema", "params": {"length": self.p["ema1_slow"], "source": "hl2"}},
            {"name": "ema3_f", "type": "ema", "params": {"length": self.p["ema3_fast"], "source": "hl2"}},
            {"name": "ema3_s", "type": "ema", "params": {"length": self.p["ema3_slow"], "source": "hl2"}},
            # HTF: 1H EMA 34/50 cloud (primary trigger)
            {"name": "htf_ema34", "type": "ema",
             "params": {"length": self.p["htf_cloud_fast"]}, "timeframe": "1H"},
            {"name": "htf_ema50", "type": "ema",
             "params": {"length": self.p["htf_cloud_slow"]}, "timeframe": "1H"},
            # Bias: 4H EMA 21
            {"name": "htf_bias_ema", "type": "ema",
             "params": {"length": self.p["htf_bias_len"]}, "timeframe": "4H"},
        ]

    def on_bar(self, bar: Bar, positions: list[Position],
               risk_context: dict) -> list[Order]:
        orders = []
        ind = bar.indicators

        # ── Indicators ──
        atr_val = ind.get("atr_14", ind.get("atr", 0))
        adx_val = ind.get("adx_data_adx", ind.get("adx", 0))
        ema3_f = ind.get("ema3_f", 0)
        ema3_s = ind.get("ema3_s", 0)
        htf_ema34 = ind.get("htf_ema34", 0)
        htf_ema50 = ind.get("htf_ema50", 0)
        htf_bias = ind.get("htf_bias_ema", 0)

        if atr_val == 0 or htf_ema34 == 0 or htf_ema50 == 0 or htf_bias == 0:
            self._update_prev(htf_ema34, htf_ema50, bar.close)
            return orders

        # ── HTF State ──
        htf_cloud_bull = htf_ema34 > htf_ema50
        htf_cloud_bear = htf_ema34 < htf_ema50
        bias_4h_bull = bar.close > htf_bias
        bias_4h_bear = bar.close < htf_bias

        # Combined HTF filter
        htf_bull_ok = htf_cloud_bull and bias_4h_bull
        htf_bear_ok = htf_cloud_bear and bias_4h_bear

        # ── LTF Confluence ──
        cloud3_bull = ema3_f > ema3_s
        cloud3_bear = ema3_f < ema3_s
        ltf_confluence_bull = cloud3_bull and bar.close > max(ema3_f, ema3_s)
        ltf_confluence_bear = cloud3_bear and bar.close < min(ema3_f, ema3_s)

        # ── Consolidation / Quality Gates ──
        adx_ok = adx_val > self.p["adx_threshold"]
        cloud_width = abs(ema3_f - ema3_s)
        cloud_width_ok = (cloud_width / atr_val) > self.p["min_cloud_atr"] if atr_val > 0 else False

        # Count gates (matching Pine V9 grading)
        gates = sum([
            adx_ok,
            htf_bull_ok or htf_bear_ok,
            adx_ok and cloud_width_ok,  # consolidation_ok proxy
            cloud_width_ok,
            True,  # slope gate simplified (we don't have multi-bar slope easily)
        ])

        # ── HTF EMA 34 Retest (PRIMARY ENTRY TRIGGER) ──
        htf_retest_long = (
            bar.low <= htf_ema34
            and bar.close > htf_ema34
            and htf_cloud_bull
            and bias_4h_bull
        )
        htf_retest_short = (
            bar.high >= htf_ema34
            and bar.close < htf_ema34
            and htf_cloud_bear
            and bias_4h_bear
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
        if htf_retest_long and gates >= 4 and risk_ok_long and not positions:
            tp1 = bar.close + risk_long * self.p["tp1_r_mult"]
            tp2 = bar.close + risk_long * self.p["tp2_r_mult"]
            orders.append(Order(
                side=Side.LONG, qty=0.02, sl=sl_long,
                tp_levels=[(tp1, 0.5), (tp2, 0.5)],
                label="ripster_L_htf34_retest",
            ))

        if htf_retest_short and gates >= 4 and risk_ok_short and not positions:
            tp1 = bar.close - risk_short * self.p["tp1_r_mult"]
            tp2 = bar.close - risk_short * self.p["tp2_r_mult"]
            orders.append(Order(
                side=Side.SHORT, qty=0.02, sl=sl_short,
                tp_levels=[(tp1, 0.5), (tp2, 0.5)],
                label="ripster_S_htf34_retest",
            ))

        # ── EXIT: HTF cloud flip OR close below/above EMA 50 ──
        prev_htf_bull = self._prev_htf_cloud_bull
        prev_ema50 = self._prev_htf_ema50
        prev_close = self._prev_close

        for pos in positions:
            if pos.side == Side.LONG:
                # HTF cloud flipped bearish
                htf_flip = htf_cloud_bear and (prev_htf_bull is True)
                # Close below HTF EMA 50
                ema50_break = (
                    bar.close < htf_ema50
                    and prev_close is not None
                    and prev_close >= (prev_ema50 or htf_ema50)
                )
                # LTF cloud flip
                ltf_flip = cloud3_bear and not cloud3_bull
                if htf_flip or ema50_break or ltf_flip:
                    orders.append(Order(
                        side=Side.SHORT, qty=pos.qty, is_exit=True,
                        exit_position_id=pos.id,
                        label="exit_" + ("htf_flip" if htf_flip else "ema50_break" if ema50_break else "ltf_flip"),
                    ))

            elif pos.side == Side.SHORT:
                htf_flip = htf_cloud_bull and (prev_htf_bull is False)
                ema50_break = (
                    bar.close > htf_ema50
                    and prev_close is not None
                    and prev_close <= (prev_ema50 or htf_ema50)
                )
                ltf_flip = cloud3_bull and not cloud3_bear
                if htf_flip or ema50_break or ltf_flip:
                    orders.append(Order(
                        side=Side.LONG, qty=pos.qty, is_exit=True,
                        exit_position_id=pos.id,
                        label="exit_" + ("htf_flip" if htf_flip else "ema50_break" if ema50_break else "ltf_flip"),
                    ))

        # ── Update previous bar state ──
        self._update_prev(htf_ema34, htf_ema50, bar.close)

        return orders

    def _update_prev(self, htf_ema34, htf_ema50, close):
        self._prev_htf_cloud_bull = htf_ema34 > htf_ema50 if htf_ema34 and htf_ema50 else None
        self._prev_htf_ema50 = htf_ema50
        self._prev_close = close
