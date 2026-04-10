"""ATR-based position sizing with daily/session range scaling."""

from __future__ import annotations
from dataclasses import dataclass


@dataclass
class SizeResult:
    """Result of position size calculation."""
    qty: float          # lots (forex) or shares (equity)
    risk_amount: float  # dollar amount at risk
    r_unit: float       # price distance per R (|entry - sl|)
    size_factor: float  # scaling factor applied (1.0 = normal)


class PositionSizer:
    """
    ATR-based position sizing with session/daily range scaling.

    Base formula: qty = (equity * risk_pct) / (atr * sl_multiplier * point_value)

    Scaling adjustments:
    - Daily range < 70% of 20-day avg -> reduce size by 30% (low vol = chop)
    - Daily range > 150% of 20-day avg -> reduce size by 20% (extreme vol = whipsaw risk)
    - London/NY overlap (13:00-17:00 UTC) -> +20% size (highest liquidity)
    - Asia session -> -30% size (low liquidity, wider spreads)
    """

    def __init__(self, risk_pct: float = 0.01, max_risk_pct: float = 0.03,
                 sl_multiplier: float = 1.5, use_range_scaling: bool = True,
                 use_session_scaling: bool = True):
        self.risk_pct = risk_pct
        self.max_risk_pct = max_risk_pct
        self.sl_multiplier = sl_multiplier
        self.use_range_scaling = use_range_scaling
        self.use_session_scaling = use_session_scaling

    def calculate(self, equity: float, entry_price: float, sl_price: float,
                  atr: float, point_value: float = 1.0,
                  daily_range: float = 0.0, avg_daily_range: float = 0.0,
                  session: str = "", lot_size: float = 100_000) -> SizeResult:
        r_unit = abs(entry_price - sl_price)
        if r_unit == 0:
            return SizeResult(qty=0, risk_amount=0, r_unit=0, size_factor=0)

        base_risk = equity * self.risk_pct
        size_factor = 1.0

        # Daily range scaling
        if self.use_range_scaling and avg_daily_range > 0 and daily_range > 0:
            range_ratio = daily_range / avg_daily_range
            if range_ratio < 0.7:
                size_factor *= 0.7    # low vol day: reduce
            elif range_ratio > 1.5:
                size_factor *= 0.8    # extreme vol: reduce

        # Session scaling
        if self.use_session_scaling and session:
            if session == "asia":
                size_factor *= 0.7
            elif session == "london_ny_overlap":
                size_factor *= 1.2

        adjusted_risk = min(base_risk * size_factor, equity * self.max_risk_pct)

        # For forex: qty in lots = risk / (r_unit_in_price * lot_size)
        # For equities: qty in shares = risk / (r_unit_in_price * point_value)
        if lot_size >= 100_000:
            qty = adjusted_risk / (r_unit * lot_size)
            qty = round(qty, 2)  # 0.01 = micro lot
        else:
            qty = adjusted_risk / (r_unit * point_value)

        return SizeResult(
            qty=max(qty, 0.01),
            risk_amount=adjusted_risk,
            r_unit=r_unit,
            size_factor=size_factor,
        )
