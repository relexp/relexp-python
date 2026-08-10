"""Wraps chapter 3's ``StateGrid`` for chapter 5's Monte Carlo domain, so
the splitting-path environment can be reused via ``SplittingPathAdapter``
without chapter 5 depending on chapter 3's types directly.

Value-equal, delegating to the wrapped ``StateGrid`` (needed since this
is used as a dict key in ``StateMemorySplitting``).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.gridrl.state_grid import StateGrid


@dataclass(frozen=True)
class StateSplittingMc:
    state: StateGrid

    @staticmethod
    def of(x: int, y: int) -> "StateSplittingMc":
        return StateSplittingMc(StateGrid.of(x, y))

    @property
    def x(self) -> int:
        return self.state.x

    @property
    def y(self) -> int:
        return self.state.y
