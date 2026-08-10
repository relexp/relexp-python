"""A dice-game state: the running sum and the number of throws so far.

``is_valid()`` is used only by the plotting code to skip printing
(sum, count) combinations that can never actually occur.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StateDice:
    sum: int
    count: int

    @staticmethod
    def of(sum_: int, count: int) -> "StateDice":
        return StateDice(sum_, count)

    @staticmethod
    def start() -> "StateDice":
        return StateDice.of(0, 0)

    def is_valid(self) -> bool:
        return (self.count == 0 and self.sum == 0) or (self.count == 1 and 1 <= self.sum <= 6)
