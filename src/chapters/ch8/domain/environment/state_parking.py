"""State of the parking lot: occupancy count, current fee, and step count.

Equality and hashing intentionally IGNORE ``n_steps`` (via
``field(compare=False)``) so that states reached at different points in a
long training run collapse onto the same tabular-memory slot whenever
occupancy and fee match -- this is what keeps ``AgentMemory``'s dict
bounded despite ``n_steps`` increasing every step of a 100,000-step run.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch8.domain.environment.fee_enum import FeeEnum

ZERO_STEPS = 0


@dataclass(frozen=True)
class StateParking:
    n_occupied: int
    fee: FeeEnum
    n_steps: int = field(default=ZERO_STEPS, compare=False)

    @staticmethod
    def of_start(n_occup: int, fee: FeeEnum) -> "StateParking":
        return StateParking.of(n_occup, fee, ZERO_STEPS)

    @staticmethod
    def of(n_occup: int, fee: FeeEnum, n_steps: int) -> "StateParking":
        return StateParking(n_occup, fee, n_steps)

    def __str__(self) -> str:
        return f"StateParking[n_occupied={self.n_occupied}, fee={self.fee}]"

    def __repr__(self) -> str:
        return self.__str__()
