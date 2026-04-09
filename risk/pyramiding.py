"""Pyramiding engine: scale in/out based on ATR and key levels."""

from __future__ import annotations
from dataclasses import dataclass
from backtester.strategies.base import Position, Side


@dataclass
class PyramidRule:
    """Configuration for a pyramid add."""
    add_trigger_atr: float      # price must move this many ATRs in favor
    add_size_fraction: float    # fraction of original size (e.g. 0.5 = half)
    move_sl_to_be: bool = True  # move prior entries' SL to breakeven on add


@dataclass
class ScaleOutRule:
    """Configuration for a scale-out level."""
    r_target: float             # close at this R-multiple
    close_fraction: float       # fraction of position to close (e.g. 0.4 = 40%)


class PyramidManager:
    """
    Manages pyramiding in and out of positions.

    Scale-in: Add to winners at defined ATR intervals.
    Each add gets its own SL; prior entries move SL to breakeven.

    Scale-out: 3-tranche exit system.
    TP1 (1.5R) = 40%, TP2 (3.0R) = 30%, Trail (remaining 30%).
    """

    DEFAULT_ADD_RULES = [
        PyramidRule(add_trigger_atr=1.0, add_size_fraction=0.5, move_sl_to_be=True),
        PyramidRule(add_trigger_atr=2.0, add_size_fraction=0.5, move_sl_to_be=True),
        PyramidRule(add_trigger_atr=3.0, add_size_fraction=0.25, move_sl_to_be=True),
    ]

    DEFAULT_SCALEOUT_RULES = [
        ScaleOutRule(r_target=1.5, close_fraction=0.4),
        ScaleOutRule(r_target=3.0, close_fraction=0.3),
        # remaining 0.3 trails via on_position_update
    ]

    def __init__(self, add_rules: list[PyramidRule] | None = None,
                 scaleout_rules: list[ScaleOutRule] | None = None,
                 max_adds: int = 3):
        self.add_rules = add_rules or self.DEFAULT_ADD_RULES
        self.scaleout_rules = scaleout_rules or self.DEFAULT_SCALEOUT_RULES
        self.max_adds = max_adds

    def check_add_signal(self, position: Position, current_price: float,
                         atr: float) -> PyramidRule | None:
        """Check if price has moved enough for a pyramid add."""
        if position.add_count >= self.max_adds:
            return None
        if position.add_count >= len(self.add_rules):
            return None

        rule = self.add_rules[position.add_count]
        if position.side == Side.LONG:
            target = position.entry_price + rule.add_trigger_atr * atr
            if current_price >= target:
                return rule
        else:
            target = position.entry_price - rule.add_trigger_atr * atr
            if current_price <= target:
                return rule

        return None

    def check_scaleout(self, position: Position, current_price: float) -> ScaleOutRule | None:
        """Check if any scale-out level is hit."""
        if position.r_unit == 0:
            return None

        if position.side == Side.LONG:
            r_current = (current_price - position.entry_price) / position.r_unit
        else:
            r_current = (position.entry_price - current_price) / position.r_unit

        # Check which TP levels haven't been hit yet (by checking remaining qty ratio)
        qty_ratio = position.qty / position.qty_initial
        for rule in self.scaleout_rules:
            # If we still have enough qty and R target is reached
            remaining_after = qty_ratio - rule.close_fraction
            if remaining_after >= -0.01 and r_current >= rule.r_target:
                return rule

        return None

    def compute_trail_stop(self, position: Position, current_price: float,
                           atr: float, trail_atr: float = 1.5) -> float | None:
        """Compute trailing stop for the remaining portion after scale-outs."""
        # Only trail after at least TP1 is hit
        if position.qty / position.qty_initial > 0.65:
            return None  # TP1 not yet hit

        if position.side == Side.LONG:
            new_trail = current_price - trail_atr * atr
            if position.trail_stop is None or new_trail > position.trail_stop:
                return new_trail
        else:
            new_trail = current_price + trail_atr * atr
            if position.trail_stop is None or new_trail < position.trail_stop:
                return new_trail

        return None
