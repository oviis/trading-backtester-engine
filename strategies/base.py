"""Strategy base class and core dataclasses for the backtesting engine."""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Side(Enum):
    LONG = "long"
    SHORT = "short"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"


@dataclass
class Order:
    """An order emitted by a strategy."""
    side: Side
    qty: float                          # fraction of equity (e.g. 0.02 = 2%)
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    sl: Optional[float] = None          # stop-loss price
    tp_levels: list[tuple[float, float]] = field(default_factory=list)
    # [(price, fraction_to_close), ...] e.g. [(1.5R, 0.4), (3R, 0.3)]
    label: str = ""
    is_exit: bool = False               # True = close existing position
    exit_position_id: Optional[int] = None  # which position to close


@dataclass
class Position:
    """A live position tracked by the engine."""
    id: int
    side: Side
    entry_price: float
    entry_bar: int
    entry_time: str
    qty: float                          # current remaining qty (lots or units)
    qty_initial: float                  # original qty at entry
    sl: float
    tp_levels: list[tuple[float, float]] = field(default_factory=list)
    trail_stop: Optional[float] = None
    trail_activation: Optional[float] = None  # price where trailing activates
    label: str = ""
    add_count: int = 0                  # how many pyramid adds
    r_unit: float = 0.0                 # initial risk per unit = |entry - sl|
    pnl_unrealized: float = 0.0


@dataclass
class Bar:
    """Single OHLCV bar with pre-computed indicators attached."""
    index: int
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    indicators: dict = field(default_factory=dict)

    @property
    def hl2(self) -> float:
        return (self.high + self.low) / 2.0

    @property
    def hlc3(self) -> float:
        return (self.high + self.low + self.close) / 3.0

    @property
    def ohlc4(self) -> float:
        return (self.open + self.high + self.low + self.close) / 4.0

    @property
    def is_bullish(self) -> bool:
        return self.close > self.open

    @property
    def is_bearish(self) -> bool:
        return self.close < self.open

    @property
    def body(self) -> float:
        return abs(self.close - self.open)

    @property
    def range(self) -> float:
        return self.high - self.low

    @property
    def body_ratio(self) -> float:
        return self.body / self.range if self.range > 0 else 0.0


@dataclass
class TradeRecord:
    """Completed trade record for metrics calculation."""
    id: int
    entry_time: str
    exit_time: str
    side: str
    entry_price: float
    exit_price: float
    qty: float
    pnl: float
    pnl_pct: float
    r_multiple: float
    bars_held: int
    exit_reason: str       # "sl", "tp1", "tp2", "tp3", "trail", "signal", "eod", "kill_switch"
    label: str = ""
    add_count: int = 0     # pyramiding adds on this trade
    commission: float = 0.0
    slippage: float = 0.0
    spread_cost: float = 0.0


@dataclass
class EquityPoint:
    """Single point on the equity curve."""
    bar_index: int
    timestamp: str
    equity: float
    cash: float
    drawdown_pct: float
    open_positions: int


@dataclass
class BacktestResult:
    """Complete result of a single backtest run."""
    strategy_name: str
    strategy_version: str
    symbol: str
    timeframe: str
    start_date: str
    end_date: str
    initial_capital: float
    final_equity: float
    params: dict
    trades: list[TradeRecord]
    equity_curve: list[EquityPoint]
    metrics: dict = field(default_factory=dict)
    score: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)


class Strategy(ABC):
    """
    Abstract base class for all strategies.

    Lifecycle:
    1. __init__(**params) — set strategy parameters
    2. required_indicators() — declare indicators for engine to pre-compute
    3. on_bar(bar, positions, risk_context) — called per bar, return Orders
    4. on_position_update(position, bar) — update trailing stops
    """

    name: str = "unnamed"
    version: str = "1.0"

    @abstractmethod
    def __init__(self, **params):
        pass

    @abstractmethod
    def required_indicators(self) -> list[dict]:
        """
        Declare indicators the engine must pre-compute before the bar loop.

        Returns list of dicts:
        [
            {"name": "ema_8", "type": "ema", "params": {"length": 8, "source": "close"}},
            {"name": "atr_14", "type": "atr", "params": {"length": 14}},
            {"name": "daily_ema50", "type": "ema", "params": {"length": 50}, "timeframe": "1D"},
            {"name": "session_vp", "type": "volume_profile", "params": {"session": "london"}},
        ]
        """
        ...

    @abstractmethod
    def on_bar(self, bar: Bar, positions: list[Position],
               risk_context: dict) -> list[Order]:
        """
        Called once per bar. Inspect bar.indicators and positions.
        Return list of Orders (entries, exits, pyramids).
        Return empty list for no action.

        risk_context contains:
            equity: current equity
            daily_pnl: PnL so far today
            daily_trades: trades taken today
            session: current session name
            killzone: current killzone or None
            atr: current ATR value
            daily_range: today's high-low range
            session_range: current session's high-low range
        """
        ...

    def on_position_update(self, position: Position, bar: Bar) -> Optional[float]:
        """
        Called each bar for each open position.
        Return new trail_stop value, or None to keep current.
        """
        return None

    def max_positions(self) -> int:
        """Max simultaneous positions (pyramiding). Default 1."""
        return 1

    def max_adds_per_position(self) -> int:
        """Max pyramid adds per position. Default 3."""
        return 3

    def warmup_bars(self) -> int:
        """Bars needed before strategy can trade (indicator lookback). Default 200."""
        return 200

    def default_params(self) -> dict:
        """Return default parameter values."""
        return {}
