"""Risk management: kill switches, daily limits, correlation guards."""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class RiskState:
    """Current risk state tracked by the engine."""
    equity: float = 0.0
    peak_equity: float = 0.0
    daily_pnl: float = 0.0
    daily_trades: int = 0
    consecutive_losses: int = 0
    current_drawdown_pct: float = 0.0
    open_position_symbols: list[str] = field(default_factory=list)
    halted: bool = False
    halt_reason: str = ""


class RiskManager:
    """
    Portfolio-level risk management with kill switches.

    Kill switches:
    - Max daily loss: 3% of equity -> stop trading for day
    - Max drawdown: 10% -> halt all new entries
    - Max consecutive losses: 5 -> reduce size by 50%
    - Correlation guard: block same-direction on correlated pairs
    """

    CORRELATED_GROUPS = [
        {"EURUSD", "EURGBP", "EURCHF", "EURCAD", "EURJPY"},
        {"GBPUSD", "GBPJPY", "GBPCAD", "GBPCHF"},
        {"USDJPY", "EURJPY", "GBPJPY", "AUDJPY", "NZDJPY"},
        {"AUDUSD", "AUDJPY", "NZDUSD", "NZDJPY"},
    ]

    def __init__(self, max_daily_loss_pct: float = 0.03,
                 max_drawdown_pct: float = 0.10,
                 max_consecutive_losses: int = 5,
                 max_daily_trades: int = 6,
                 size_reduction_on_streak: float = 0.5,
                 use_correlation_guard: bool = True):
        self.max_daily_loss_pct = max_daily_loss_pct
        self.max_drawdown_pct = max_drawdown_pct
        self.max_consecutive_losses = max_consecutive_losses
        self.max_daily_trades = max_daily_trades
        self.size_reduction_on_streak = size_reduction_on_streak
        self.use_correlation_guard = use_correlation_guard

    def check_entry_allowed(self, state: RiskState, symbol: str = "",
                            side: str = "") -> tuple[bool, str]:
        """Check if a new entry is allowed given current risk state."""
        if state.halted:
            return False, f"halted: {state.halt_reason}"

        # Daily loss limit
        if state.equity > 0:
            daily_loss_pct = abs(min(state.daily_pnl, 0)) / state.equity
            if daily_loss_pct >= self.max_daily_loss_pct:
                return False, f"daily_loss_limit ({daily_loss_pct:.1%} >= {self.max_daily_loss_pct:.1%})"

        # Max drawdown
        if state.current_drawdown_pct >= self.max_drawdown_pct * 100:
            return False, f"max_drawdown ({state.current_drawdown_pct:.1f}% >= {self.max_drawdown_pct*100:.0f}%)"

        # Daily trade limit
        if state.daily_trades >= self.max_daily_trades:
            return False, f"daily_trade_limit ({state.daily_trades} >= {self.max_daily_trades})"

        # Correlation guard
        if self.use_correlation_guard and symbol:
            base = symbol.replace("=X", "").replace("/", "").upper()
            for group in self.CORRELATED_GROUPS:
                if base in group:
                    for open_sym in state.open_position_symbols:
                        open_base = open_sym.replace("=X", "").replace("/", "").upper()
                        if open_base in group and open_base != base:
                            return False, f"correlation_guard ({base} correlated with {open_base})"

        return True, ""

    def get_size_multiplier(self, state: RiskState) -> float:
        """Return size multiplier based on consecutive losses."""
        if state.consecutive_losses >= self.max_consecutive_losses:
            return self.size_reduction_on_streak
        return 1.0

    def update_state(self, state: RiskState, equity: float,
                     trade_pnl: float | None = None,
                     new_day: bool = False) -> RiskState:
        """Update risk state after equity change or new trade."""
        state.equity = equity
        state.peak_equity = max(state.peak_equity, equity)

        if state.peak_equity > 0:
            state.current_drawdown_pct = (
                (state.peak_equity - equity) / state.peak_equity * 100
            )

        if new_day:
            state.daily_pnl = 0.0
            state.daily_trades = 0
            state.halted = False
            state.halt_reason = ""

        if trade_pnl is not None:
            state.daily_pnl += trade_pnl
            state.daily_trades += 1
            if trade_pnl < 0:
                state.consecutive_losses += 1
            else:
                state.consecutive_losses = 0

        # Check for halt conditions
        if state.current_drawdown_pct >= self.max_drawdown_pct * 100:
            state.halted = True
            state.halt_reason = f"drawdown {state.current_drawdown_pct:.1f}%"

        return state
