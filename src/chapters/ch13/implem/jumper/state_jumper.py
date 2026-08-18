"""A jumper state: current height and horizontal position. Full (height,
x_pos) equality/hash -- Java's ``hashCode`` quirk of hashing only
``height`` is not replicated (no chapter behavior relies on it, and
``posWithCoins`` membership genuinely needs both fields to match).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StateJumper:
    height: int
    x_pos: int

    @staticmethod
    def zero_height() -> "StateJumper":
        return StateJumper(0, 0)

    @staticmethod
    def of_height(height: int) -> "StateJumper":
        return StateJumper(height, 0)

    @staticmethod
    def of(height: int, x_pos: int) -> "StateJumper":
        return StateJumper(height, x_pos)

    def create_next(self, action: "ActionJumper") -> "StateJumper":
        return StateJumper(self.height + action.delta, self.x_pos + 1)

    def create_next_same_height(self) -> "StateJumper":
        return StateJumper(self.height, self.x_pos + 1)
