from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class TimeBudget:
    """
    Runtime information about the clock when the engine is asked to move.
    """

    remaining_ms: int
    increment_ms: int = 0
    moves_to_go: Optional[int] = None


@dataclass
class TimeManagerConfig:
    """
    Heuristics that control per-move time allocation.
    """

    min_time_ms: int = 75
    max_time_ms: Optional[int] = None
    move_overhead_ms: int = 150
    reserve_fraction: float = 0.08
    moves_to_go_fallback: int = 30
    aggression: float = 1.0
    panic_time_ms: int = 1_500
    increment_factor: float = 0.65


class TimeManager:
    def __init__(self, config: TimeManagerConfig):
        self.config = config

    def allocate(self, budget: TimeBudget, fullmove_number: int) -> Optional[int]:
        """
        Decide how many milliseconds the search should consume for the next move.
        """

        remaining = max(0, budget.remaining_ms)
        if remaining == 0:
            return self.config.min_time_ms

        moves_left = budget.moves_to_go
        if moves_left is None:
            moves_left = max(1, self.config.moves_to_go_fallback - (fullmove_number - 1))
        moves_left = max(1, moves_left)

        effective_bank = max(0, remaining - self.config.move_overhead_ms)
        base = effective_bank / moves_left
        base += budget.increment_ms * self.config.increment_factor
        spend = base * self.config.aggression

        reserve = remaining * self.config.reserve_fraction
        if effective_bank > reserve:
            spend = min(spend, effective_bank - reserve)

        if remaining < self.config.panic_time_ms:
            spend = min(spend, remaining * 0.5)

        spend = max(self.config.min_time_ms, spend)
        if self.config.max_time_ms is not None:
            spend = min(spend, self.config.max_time_ms)

        return int(max(self.config.min_time_ms, spend))

