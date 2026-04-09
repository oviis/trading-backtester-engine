"""Transaction cost modeling: commission, slippage, spread, market impact."""

from __future__ import annotations
import math
from dataclasses import dataclass
from backtester.config import (
    FOREX_SPREADS_PIPS, FOREX_COMMISSION_PER_LOT, FOREX_LOT_SIZE,
    FOREX_PIP_VALUES, DEFAULT_COMMISSION_PCT, DEFAULT_SLIPPAGE_PCT,
)


@dataclass
class CostBreakdown:
    """Breakdown of all costs for a single trade entry/exit."""
    commission: float = 0.0
    spread_cost: float = 0.0
    slippage: float = 0.0
    market_impact: float = 0.0

    @property
    def total(self) -> float:
        return self.commission + self.spread_cost + self.slippage + self.market_impact


class ForexCostModel:
    """
    Realistic FOREX transaction cost model.

    Components:
    - Spread: pair-specific bid-ask spread in pips
    - Commission: per-lot fee (ECN broker model)
    - Slippage: ATR-proportional random slippage
    - Market impact: sqrt(size/volume) * volatility
    """

    def __init__(self, spread_multiplier: float = 1.0,
                 commission_per_lot: float = FOREX_COMMISSION_PER_LOT,
                 slippage_atr_frac: float = 0.05):
        self.spread_multiplier = spread_multiplier
        self.commission_per_lot = commission_per_lot
        self.slippage_atr_frac = slippage_atr_frac

    def calculate(self, symbol: str, price: float, qty_lots: float,
                  atr: float, volume: float = 0.0) -> CostBreakdown:
        base_symbol = symbol.replace("=X", "").replace("/", "").upper()

        # Spread cost
        spread_pips = FOREX_SPREADS_PIPS.get(base_symbol, 2.0) * self.spread_multiplier
        pip_value = FOREX_PIP_VALUES.get(base_symbol, 10.0)
        spread_cost = spread_pips * pip_value * qty_lots / 2.0  # half-spread per side

        # Commission
        commission = self.commission_per_lot * qty_lots

        # Slippage (proportional to ATR)
        slippage_price = atr * self.slippage_atr_frac
        slippage = slippage_price * qty_lots * FOREX_LOT_SIZE

        # Market impact (only for larger positions)
        market_impact = 0.0
        if volume > 0 and qty_lots > 0.5:
            impact_frac = math.sqrt(qty_lots * FOREX_LOT_SIZE / max(volume, 1))
            market_impact = impact_frac * atr * qty_lots * FOREX_LOT_SIZE * 0.01

        return CostBreakdown(
            commission=commission,
            spread_cost=spread_cost,
            slippage=abs(slippage),
            market_impact=market_impact,
        )

    def adjusted_fill_price(self, symbol: str, price: float,
                            is_buy: bool, atr: float) -> float:
        """Return fill price adjusted for half-spread + slippage."""
        base_symbol = symbol.replace("=X", "").replace("/", "").upper()
        spread_pips = FOREX_SPREADS_PIPS.get(base_symbol, 2.0) * self.spread_multiplier

        # Convert pips to price
        if "JPY" in base_symbol:
            pip_size = 0.01
        elif base_symbol == "XAUUSD":
            pip_size = 0.1
        else:
            pip_size = 0.0001

        half_spread = (spread_pips / 2.0) * pip_size
        slippage = atr * self.slippage_atr_frac

        if is_buy:
            return price + half_spread + slippage
        else:
            return price - half_spread - slippage


class EquityCostModel:
    """Simple percentage-based cost model for stocks/indices."""

    def __init__(self, commission_pct: float = DEFAULT_COMMISSION_PCT,
                 slippage_pct: float = DEFAULT_SLIPPAGE_PCT):
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct

    def calculate(self, price: float, qty: float, **kwargs) -> CostBreakdown:
        notional = price * qty
        return CostBreakdown(
            commission=notional * self.commission_pct,
            slippage=notional * self.slippage_pct,
        )

    def adjusted_fill_price(self, price: float, is_buy: bool, **kwargs) -> float:
        adj = price * self.slippage_pct
        return price + adj if is_buy else price - adj
