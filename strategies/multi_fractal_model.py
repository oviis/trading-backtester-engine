"""
MultiFractalModel (MFM) V5 — Multi-timeframe fractal alignment strategy.

State machine: HTF Bias → C2 displacement → CISD → FVG retracement → ENTRY.

V5 change from V3: fvg_max_age_bars 30→25 (fresher FVGs only).
V3 key design: NO strategy-side exits — engine SL/TP handles everything.

Synced from live strategy: trading/strategies/multi_fractal_model/
Date: 2026-04-10
"""

from __future__ import annotations
from enum import Enum
from backtester.strategies.base import Strategy, Bar, Position, Order, Side


class _State(str, Enum):
    IDLE = "IDLE"
    HTF_ALIGNED = "HTF_ALIGNED"
    C2_DETECTED = "C2"
    CISD_CONFIRMED = "CISD"


class _FVGZone:
    """Tracks a detected 3-candle Fair Value Gap."""

    def __init__(self, top: float, bottom: float, is_bull: bool, bar_index: int):
        self.top = top
        self.bottom = bottom
        self.is_bull = is_bull
        self.bar_index = bar_index


class _Setup:
    """Tracks one active setup through the state machine."""

    def __init__(self, direction: str, bar: Bar, state: _State = _State.C2_DETECTED):
        self.direction = direction  # "BUY" or "SELL"
        self.state = state
        self.c2_high = bar.high
        self.c2_low = bar.low
        self.c2_close = bar.close
        self.c2_bar = bar.index
        self.cisd_bar = -1
        self.bars_since_c2 = 0

    @property
    def stop_loss(self) -> float:
        return self.c2_low if self.direction == "BUY" else self.c2_high

    def is_expired(self, expiry: int) -> bool:
        return self.bars_since_c2 > expiry


# HTF pair lookup: entry_tf → (htf1, htf2)
_HTF_PAIRS = {
    "5m": ("1H", "4H"),
    "15m": ("1H", "4H"),
    "1H": ("4H", "1D"),
    "4H": ("1D", "1W"),
}


class MultiFractalModel(Strategy):
    name = "multi_fractal_model"
    version = "V5"

    def __init__(self, **params):
        defaults = {
            # Entry timeframe (determines HTF pair)
            "entry_tf": "1H",
            # C2 displacement thresholds — V3: tighter for quality
            "c2_body_atr_min": 0.7,
            "c2_body_ratio_min": 0.5,
            # CISD
            "cisd_lookback": 15,
            # FVG retracement
            "fvg_accept_pct": 0.8,
            "fvg_max_age_bars": 25,
            # Risk — V3: balanced SL
            "sl_buffer_atr": 0.5,
            "tp1_r_mult": 1.5,
            "tp1_pct": 0.5,
            "tp2_r_mult": 3.0,
            "tp2_pct": 0.5,
            "max_risk_pct": 5.0,
            # Setup management
            "setup_expiry_bars": 80,
            "max_positions": 1,
            # Killzone filter
            "require_killzone": True,
        }
        self.p = {**defaults, **params}

        # Resolve HTF pair
        entry_tf = self.p["entry_tf"]
        self._htf1, self._htf2 = _HTF_PAIRS.get(entry_tf, ("4H", "1D"))

        # State
        self._setup: _Setup | None = None
        self._htf_direction: str | None = None  # "BUY", "SELL", or None
        self._prev_bars: list[Bar] = []
        self._fvg_zones: list[_FVGZone] = []

    def default_params(self) -> dict:
        return self.p.copy()

    def max_positions(self) -> int:
        return self.p["max_positions"]

    def warmup_bars(self) -> int:
        return 60

    def required_indicators(self) -> list[dict]:
        return [
            {"name": "atr", "type": "atr", "params": {"length": 14}},
            {"name": "htf1_ema50", "type": "ema",
             "params": {"length": 50}, "timeframe": self._htf1},
            {"name": "htf2_ema50", "type": "ema",
             "params": {"length": 50}, "timeframe": self._htf2},
        ]

    def on_bar(self, bar: Bar, positions: list[Position],
               risk_context: dict) -> list[Order]:
        orders: list[Order] = []
        ind = bar.indicators
        atr_val = ind.get("atr_14", ind.get("atr", 0))

        if atr_val == 0:
            self._track_bar(bar)
            return orders

        # ── HTF Bias Check ──
        htf1_ema = ind.get("htf1_ema50", None)
        htf2_ema = ind.get("htf2_ema50", None)

        prev_htf_direction = self._htf_direction
        self._htf_direction = self._check_htf_bias(bar, htf1_ema, htf2_ema)

        # V3: HTF flip only resets the setup — let engine SL/TP handle position exits.
        # Strategy-side exits were cutting 50%+ of trades short in V1/V2.
        if prev_htf_direction and self._htf_direction != prev_htf_direction:
            self._setup = None

        # ── Swing tracking ──
        lookback = self.p["cisd_lookback"]
        recent = self._prev_bars[-lookback:] if self._prev_bars else []
        swing_high = max(b.high for b in recent) if recent else bar.high
        swing_low = min(b.low for b in recent) if recent else bar.low

        # ── FVG detection (3-candle) ──
        self._detect_fvg(bar, atr_val)
        self._expire_fvg(bar)

        # ── Expire stale setup ──
        if self._setup and self._setup.is_expired(self.p["setup_expiry_bars"]):
            self._setup = None

        if self._setup:
            self._setup.bars_since_c2 += 1

        # ── State Machine ──

        # 1. No setup active — need HTF alignment first, then look for C2
        if self._setup is None and self._htf_direction:
            c2_dir = self._detect_c2(bar, atr_val)
            if c2_dir and c2_dir == self._htf_direction:
                self._setup = _Setup(c2_dir, bar)

        # 2. C2 detected — look for CISD
        elif self._setup and self._setup.state == _State.C2_DETECTED:
            if self._detect_cisd(bar, swing_high, swing_low):
                self._setup.state = _State.CISD_CONFIRMED
                self._setup.cisd_bar = bar.index

        # 3. CISD confirmed — look for FVG retracement entry
        elif self._setup and self._setup.state == _State.CISD_CONFIRMED:
            if not positions or len(positions) < self.p["max_positions"]:
                order = self._try_fvg_entry(bar, atr_val, risk_context)
                if order:
                    orders.append(order)
                    self._setup = None  # immediate reset for next setup

        # V3: no strategy-side exits — engine SL/TP handles all exits.

        self._track_bar(bar)
        return orders

    # ── HTF Bias ──

    def _check_htf_bias(self, bar: Bar, htf1_ema: float | None,
                        htf2_ema: float | None) -> str | None:
        """Both HTF EMAs must agree. Returns 'BUY', 'SELL', or None."""
        if htf1_ema is None or htf2_ema is None:
            return None

        htf1_bull = bar.close > htf1_ema
        htf2_bull = bar.close > htf2_ema
        htf1_bear = bar.close < htf1_ema
        htf2_bear = bar.close < htf2_ema

        if htf1_bull and htf2_bull:
            return "BUY"
        if htf1_bear and htf2_bear:
            return "SELL"
        return None

    # ── C2 Displacement ──

    def _detect_c2(self, bar: Bar, atr_val: float) -> str | None:
        """Detect displacement candle matching HTF direction."""
        body = bar.body
        rng = bar.range
        if rng == 0 or atr_val == 0:
            return None

        body_atr = body / atr_val
        body_ratio = body / rng

        if body_atr < self.p["c2_body_atr_min"]:
            return None
        if body_ratio < self.p["c2_body_ratio_min"]:
            return None

        if bar.is_bullish:
            return "BUY"
        if bar.is_bearish:
            return "SELL"
        return None

    # ── CISD ──

    def _detect_cisd(self, bar: Bar, swing_high: float, swing_low: float) -> bool:
        """Close beyond recent swing = change in state of delivery."""
        if not self._setup:
            return False
        if self._setup.direction == "BUY":
            return bar.close > swing_high
        return bar.close < swing_low

    # ── FVG Detection ──

    def _detect_fvg(self, bar: Bar, atr_val: float):
        """Detect true 3-candle FVGs from rolling bar window."""
        if len(self._prev_bars) < 2:
            return

        b0 = self._prev_bars[-2]  # 2 bars ago
        b1 = self._prev_bars[-1]  # 1 bar ago (middle candle)
        b2 = bar                  # current bar

        min_gap = atr_val * 0.1  # minimum gap size

        # Bullish FVG: bar[-2].high < bar[0].low
        gap_bull = b2.low - b0.high
        if gap_bull > min_gap:
            self._fvg_zones.append(
                _FVGZone(top=b2.low, bottom=b0.high, is_bull=True,
                         bar_index=b1.index))

        # Bearish FVG: bar[-2].low > bar[0].high
        gap_bear = b0.low - b2.high
        if gap_bear > min_gap:
            self._fvg_zones.append(
                _FVGZone(top=b0.low, bottom=b2.high, is_bull=False,
                         bar_index=b1.index))

    def _expire_fvg(self, bar: Bar):
        """Remove FVGs older than max_age_bars."""
        max_age = self.p["fvg_max_age_bars"]
        self._fvg_zones = [
            z for z in self._fvg_zones
            if bar.index - z.bar_index <= max_age
        ]

    # ── FVG Retracement Entry ──

    def _try_fvg_entry(self, bar: Bar, atr_val: float,
                       risk_context: dict) -> Order | None:
        """Check if price retests an active FVG zone during a killzone."""
        setup = self._setup
        if not setup:
            return None

        # Killzone filter (auto-skip for stocks)
        if self.p["require_killzone"]:
            kz = risk_context.get("killzone")
            session = risk_context.get("session", "")
            # If session detection is active (forex), enforce killzone
            if session and kz not in ("london_kz", "ny_kz"):
                return None

        fvg_pct = self.p["fvg_accept_pct"]

        # Find matching FVG zone
        for fvg in self._fvg_zones:
            if setup.direction == "BUY" and fvg.is_bull:
                # Price must dip into the FVG zone
                threshold = fvg.bottom + (fvg.top - fvg.bottom) * fvg_pct
                if bar.low <= threshold and bar.close > fvg.bottom:
                    return self._build_entry_order(
                        bar, atr_val, setup, Side.LONG)

            elif setup.direction == "SELL" and not fvg.is_bull:
                threshold = fvg.top - (fvg.top - fvg.bottom) * fvg_pct
                if bar.high >= threshold and bar.close < fvg.top:
                    return self._build_entry_order(
                        bar, atr_val, setup, Side.SHORT)

        return None

    def _build_entry_order(self, bar: Bar, atr_val: float,
                           setup: _Setup, side: Side) -> Order | None:
        """Build entry order with SL/TP, check risk limits."""
        sl_buffer = atr_val * self.p["sl_buffer_atr"]

        if side == Side.LONG:
            sl = setup.c2_low - sl_buffer
            risk = bar.close - sl
        else:
            sl = setup.c2_high + sl_buffer
            risk = sl - bar.close

        if risk <= 0 or bar.close <= 0:
            return None

        risk_pct = risk / bar.close * 100
        if risk_pct > self.p["max_risk_pct"]:
            return None

        tp1 = bar.close + risk * self.p["tp1_r_mult"] if side == Side.LONG \
            else bar.close - risk * self.p["tp1_r_mult"]
        tp2 = bar.close + risk * self.p["tp2_r_mult"] if side == Side.LONG \
            else bar.close - risk * self.p["tp2_r_mult"]

        label_dir = "L" if side == Side.LONG else "S"
        return Order(
            side=side,
            qty=0.02,
            sl=sl,
            tp_levels=[
                (tp1, self.p["tp1_pct"]),
                (tp2, self.p["tp2_pct"]),
            ],
            label=f"mfm_{label_dir}_fvg_retest",
        )

    # ── Bar tracking ──

    def _track_bar(self, bar: Bar):
        self._prev_bars.append(bar)
        if len(self._prev_bars) > 40:
            self._prev_bars = self._prev_bars[-40:]
