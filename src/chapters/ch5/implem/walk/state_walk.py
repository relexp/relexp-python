"""A single position on chapter 5's 1-D random walk."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StateWalk:
    x: int

    @staticmethod
    def of(x: int) -> "StateWalk":
        return StateWalk(x)
