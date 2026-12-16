from dataclasses import dataclass, field
from datetime import date
from typing import Dict, Optional


@dataclass
class StrategyDayState:
    starting_capital: float = 100_000.0
    available_capital: float = 100_000.0
    deployed_capital: float = 0.0
    trades_taken: int = 0
    consecutive_losses: int = 0
    realized_pnl: float = 0.0
    day_closed: bool = False
    close_reason: str = ""


class DailyRiskController:
    """
    Enforces per-strategy ₹1,00,000 capital cap, 4-5 max trades/day,
    and automatic day shutdown on 2 consecutive losses.
    """

    def __init__(
        self,
        capital_per_strategy: float = 100_000.0,
        max_trades_per_day: int = 5,          # Set 4 or 5 as needed
        max_consecutive_losses: int = 2,
        share_trade_cap_globally: bool = False,
    ):
        self.capital_per_strategy = capital_per_strategy
        self.max_trades_per_day = max_trades_per_day
        self.max_consecutive_losses = max_consecutive_losses
        self.share_trade_cap_globally = share_trade_cap_globally

        self.current_date: Optional[date] = None
        self.strategies: Dict[str, StrategyDayState] = {}

    def _reset_if_new_day(self, trade_date: date) -> None:
        if self.current_date != trade_date:
            self.current_date = trade_date
            self.strategies = {}

    def get_state(self, strategy_id: str, trade_date: date) -> StrategyDayState:
        self._reset_if_new_day(trade_date)
        if strategy_id not in self.strategies:
            self.strategies[strategy_id] = StrategyDayState(
                starting_capital=self.capital_per_strategy,
                available_capital=self.capital_per_strategy,
            )
        return self.strategies[strategy_id]

    def total_trades_today(self, trade_date: date) -> int:
        self._reset_if_new_day(trade_date)
        return sum(s.trades_taken for s in self.strategies.values())

    def can_enter(
        self,
        strategy_id: str,
        trade_date: date,
        unit_price: float,
        lot_size: int = 1,
    ) -> tuple[bool, int, str]:
        """
        Checks all daily limits and returns (allowed, executable_qty, reason).
        """
        state = self.get_state(strategy_id, trade_date)

        if state.day_closed:
            return False, 0, f"[{strategy_id}] Day closed: {state.close_reason}"

        if state.consecutive_losses >= self.max_consecutive_losses:
            state.day_closed = True
            state.close_reason = f"{self.max_consecutive_losses} consecutive losses hit"
            return False, 0, f"[{strategy_id}] {state.close_reason}"

        trades_count = (
            self.total_trades_today(trade_date)
            if self.share_trade_cap_globally
            else state.trades_taken
        )
        if trades_count >= self.max_trades_per_day:
            state.day_closed = True
            state.close_reason = f"Max daily trades ({self.max_trades_per_day}) reached"
            return False, 0, f"[{strategy_id}] {state.close_reason}"

        if unit_price <= 0 or lot_size <= 0:
            return False, 0, f"[{strategy_id}] Invalid price or lot size"

        # Enforce strict ₹1,00,000 allocation cap per strategy
        usable_capital = min(state.available_capital, self.capital_per_strategy)
        cost_per_lot = unit_price * lot_size
        max_lots = int(usable_capital // cost_per_lot)

        if max_lots < 1:
            return (
                False,
                0,
                f"[{strategy_id}] Insufficient capital (₹{usable_capital:,.2f}) for 1 lot (₹{cost_per_lot:,.2f})",
            )

        qty = max_lots * lot_size
        return True, qty, "OK"

    def record_entry(
        self,
        strategy_id: str,
        trade_date: date,
        entry_price: float,
        qty: int,
    ) -> None:
        state = self.get_state(strategy_id, trade_date)
        capital_used = entry_price * qty
        state.deployed_capital += capital_used
        state.available_capital = max(0.0, state.available_capital - capital_used)
        state.trades_taken += 1

    def record_exit(
        self,
        strategy_id: str,
        trade_date: date,
        entry_price: float,
        exit_price: float,
        qty: int,
        side: str = "BUY",
    ) -> StrategyDayState:
        state = self.get_state(strategy_id, trade_date)
        capital_released = entry_price * qty

        if side.upper() == "BUY":
            pnl = (exit_price - entry_price) * qty
        else:
            pnl = (entry_price - exit_price) * qty

        state.deployed_capital = max(0.0, state.deployed_capital - capital_released)
        state.available_capital = min(
            self.capital_per_strategy,
            state.available_capital + capital_released + pnl,
        )
        state.realized_pnl += pnl

        if pnl < 0:
            state.consecutive_losses += 1
            if state.consecutive_losses >= self.max_consecutive_losses:
                state.day_closed = True
                state.close_reason = (
                    f"Closed day after {state.consecutive_losses} consecutive losses "
                    f"(Day PnL: ₹{state.realized_pnl:,.2f})"
                )
        elif pnl > 0:
            state.consecutive_losses = 0

        if state.trades_taken >= self.max_trades_per_day and not state.day_closed:
            state.day_closed = True
            state.close_reason = f"Completed max {self.max_trades_per_day} trades for the day"

        return state
