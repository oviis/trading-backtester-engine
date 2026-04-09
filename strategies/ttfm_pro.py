"""
TTFM Pro V2 — Backtester implementation (Fractal Model by TTrades x Toodegrees).

State machine: C2 displacement → CISD confirmation → C3/C4 retracement → ENTRY.
Uses FVG detection as proxy for the retracement zone.

V2: Wait for retracement after CISD instead of immediate entry.
    C3/C4 candles represent price returning to the FVG/IFVG zone.

Synced from live strategy: trading/strategies/ttfm_pro/
Date: 2026-04-09
"""

from __future__ import annotations
from enum import Enum
from backtester.strategies.base import Strategy, Bar, Position, Order, Side


class _State(str, Enum):
    IDLE = "IDLE"
    C2_DETECTED = "C2"
    CISD_CONFIRMED = "CISD"
    ENTERED = "ENTERED"


class _Setup:
    """Tracks one active setup per direction."""

    def __init__(self, direction: str, bar: Bar):
        self.direction = direction  # "BUY" or "SELL"
        self.state = _State.C2_DETECTED
        self.c2_high = bar.high
        self.c2_low = bar.low
        self.c2_close = bar.close
        self.c2_bar = bar.index
        self.cisd_bar = -1
        self.bars_since_c2 = 0

    @property
    def stop_loss(self) -> float:
        return self.c2_low if self.direction == "BUY" else self.c2_high

    @property
    def is_expired(self) -> bool:
        return self.bars_since_c2 > 50  # expire after ~50 bars


class TtfmPro(Strategy):
    name = "ttfm_pro"
    version = "V2"

    def __init__(self, **params):
        defaults = {
            # C2 displacement detection
            "c2_body_atr_min": 1.0,       # min body size as ATR multiple
            "c2_body_ratio_min": 0.6,     # min body/range ratio (strong candle)
            # CISD: change in state of delivery
            "cisd_lookback": 10,          # bars to look back for swing H/L
            # Retracement zone
            "retrace_fvg_pct": 0.5,       # how deep into FVG zone = valid retest
            # Risk
            "sl_buffer_atr": 0.2,
            "tp1_r_mult": 2.0,
            "tp2_r_mult": 4.0,
            "max_risk_pct": 3.0,
            # Expiry
            "setup_expiry_bars": 50,
        }
        self.p = {**defaults, **params}
        # State machine
        self._setup: _Setup | None = None
        self._prev_bars: list[Bar] = []  # small rolling window
        self._prev_swing_high = 0.0
        self._prev_swing_low = float("inf")

    def default_params(self) -> dict:
        return self.p.copy()

    def warmup_bars(self) -> int:
        return 50

    def required_indicators(self) -> list[dict]:
        return [
            {"name": "atr", "type": "atr", "params": {"length": 14}},
            {"name": "adx_data", "type": "adx", "params": {"length": 14}},
            # HTF bias (optional — can filter by 1H trend)
            {"name": "htf_ema50", "type": "ema",
             "params": {"length": 50}, "timeframe": "1H"},
        ]

    def on_bar(self, bar: Bar, positions: list[Position],
               risk_context: dict) -> list[Order]:
        orders = []
        ind = bar.indicators
        atr_val = ind.get("atr_14", ind.get("atr", 0))
        htf_ema = ind.get("htf_ema50", 0)

        if atr_val == 0:
            self._track_bar(bar)
            return orders

        # ── Swing tracking (for CISD detection) ──
        lookback = self.p["cisd_lookback"]
        recent_highs = [b.high for b in self._prev_bars[-lookback:]]
        recent_lows = [b.low for b in self._prev_bars[-lookback:]]
        swing_high = max(recent_highs) if recent_highs else bar.high
        swing_low = min(recent_lows) if recent_lows else bar.low

        # ── Expire stale setups ──
        if self._setup and self._setup.is_expired:
            self._setup = None

        if self._setup:
            self._setup.bars_since_c2 += 1

        # ── State Machine ──

        # 1. Detect C2 displacement candle (no active setup)
        if self._setup is None and not positions:
            c2_dir = self._detect_c2(bar, atr_val)
            if c2_dir:
                # Optional HTF bias filter
                if htf_ema > 0:
                    if c2_dir == "BUY" and bar.close < htf_ema:
                        c2_dir = None
                    elif c2_dir == "SELL" and bar.close > htf_ema:
                        c2_dir = None
                if c2_dir:
                    self._setup = _Setup(c2_dir, bar)

        # 2. Detect CISD after C2
        elif self._setup and self._setup.state == _State.C2_DETECTED:
            if self._detect_cisd(bar, swing_high, swing_low):
                self._setup.state = _State.CISD_CONFIRMED
                self._setup.cisd_bar = bar.index

        # 3. Detect C3/C4 retracement after CISD → EXECUTE
        elif self._setup and self._setup.state == _State.CISD_CONFIRMED and not positions:
            order = self._detect_retracement_entry(bar, atr_val)
            if order:
                orders.append(order)
                self._setup.state = _State.ENTERED

        # ── EXIT: close on SL breach or trend flip ──
        for pos in positions:
            if pos.side == Side.LONG:
                # SL already handled by engine, but also exit on bearish structure
                if self._setup and bar.close < self._setup.c2_low:
                    orders.append(Order(
                        side=Side.SHORT, qty=pos.qty, is_exit=True,
                        exit_position_id=pos.id, label="exit_c2_break",
                    ))
                    self._setup = None
            elif pos.side == Side.SHORT:
                if self._setup and bar.close > self._setup.c2_high:
                    orders.append(Order(
                        side=Side.LONG, qty=pos.qty, is_exit=True,
                        exit_position_id=pos.id, label="exit_c2_break",
                    ))
                    self._setup = None

        self._track_bar(bar)
        return orders

    # ── Detection helpers ──

    def _detect_c2(self, bar: Bar, atr_val: float) -> str | None:
        """
        C2 = displacement candle: large body, strong close, engulfing prior range.
        Returns "BUY" or "SELL" or None.
        """
        body = abs(bar.close - bar.open)
        rng = bar.high - bar.low
        if rng == 0:
            return None

        body_ratio = body / rng
        body_atr = body / atr_val if atr_val > 0 else 0

        if body_atr < self.p["c2_body_atr_min"]:
            return None
        if body_ratio < self.p["c2_body_ratio_min"]:
            return None

        # Check engulfing: C2 body engulfs prior candle body
        if len(self._prev_bars) < 1:
            return None
        prev = self._prev_bars[-1]
        prev_body_high = max(prev.open, prev.close)
        prev_body_low = min(prev.open, prev.close)

        if bar.is_bullish and bar.close > prev_body_high and bar.open <= prev_body_low:
            return "BUY"
        if bar.is_bearish and bar.close < prev_body_low and bar.open >= prev_body_high:
            return "SELL"

        # Even without full engulfing, a very strong displacement qualifies
        if body_atr >= 1.5:
            if bar.is_bullish:
                return "BUY"
            if bar.is_bearish:
                return "SELL"

        return None

    def _detect_cisd(self, bar: Bar, swing_high: float, swing_low: float) -> bool:
        """
        CISD = Change in State of Delivery.
        Bullish: price breaks above the swing high formed before/during C2.
        Bearish: price breaks below the swing low.
        """
        if not self._setup:
            return False

        if self._setup.direction == "BUY":
            # Price must break above the swing high (delivery shifts bullish)
            return bar.close > swing_high and bar.close > self._setup.c2_high
        else:
            return bar.close < swing_low and bar.close < self._setup.c2_low

    def _detect_retracement_entry(self, bar: Bar, atr_val: float) -> Order | None:
        """
        C3/C4 retracement: price returns to the FVG zone created by C2.
        The FVG zone is approximated as the area between C2 close and the
        previous candle's high (for bullish) or low (for bearish).
        """
        setup = self._setup
        if not setup:
            return None

        # Define the retracement zone (FVG proxy)
        if setup.direction == "BUY":
            # Bullish FVG zone: gap between C2 close and C2 low area
            fvg_top = setup.c2_close
            fvg_bot = setup.c2_low
            fvg_mid = (fvg_top + fvg_bot) / 2

            # Price must dip into the zone then close above it
            if bar.low <= fvg_mid and bar.close > fvg_bot:
                sl = setup.c2_low - atr_val * self.p["sl_buffer_atr"]
                risk = bar.close - sl
                risk_pct = (risk / bar.close * 100) if bar.close > 0 else 0

                if risk_pct > self.p["max_risk_pct"] or risk_pct <= 0:
                    return None

                tp1 = bar.close + risk * self.p["tp1_r_mult"]
                tp2 = bar.close + risk * self.p["tp2_r_mult"]
                return Order(
                    side=Side.LONG, qty=0.02, sl=sl,
                    tp_levels=[(tp1, 0.5), (tp2, 0.5)],
                    label="ttfm_L_c3c4_retest",
                )

        else:  # SELL
            fvg_top = setup.c2_high
            fvg_bot = setup.c2_close
            fvg_mid = (fvg_top + fvg_bot) / 2

            if bar.high >= fvg_mid and bar.close < fvg_top:
                sl = setup.c2_high + atr_val * self.p["sl_buffer_atr"]
                risk = sl - bar.close
                risk_pct = (risk / bar.close * 100) if bar.close > 0 else 0

                if risk_pct > self.p["max_risk_pct"] or risk_pct <= 0:
                    return None

                tp1 = bar.close - risk * self.p["tp1_r_mult"]
                tp2 = bar.close - risk * self.p["tp2_r_mult"]
                return Order(
                    side=Side.SHORT, qty=0.02, sl=sl,
                    tp_levels=[(tp1, 0.5), (tp2, 0.5)],
                    label="ttfm_S_c3c4_retest",
                )

        return None

    def _track_bar(self, bar: Bar):
        """Keep a rolling window of recent bars for swing/engulfing detection."""
        self._prev_bars.append(bar)
        if len(self._prev_bars) > 30:
            self._prev_bars = self._prev_bars[-30:]
