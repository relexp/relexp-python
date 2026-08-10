"""The four compass-direction actions available in a grid environment.

Each member carries ``(delta_x, delta_y, arrow)``; ``str(action)``
returns the arrow glyph rather than the member name.
"""
from __future__ import annotations

import random
from enum import Enum


class ActionGrid(Enum):
    N = (0, 1, "\u2191")
    E = (1, 0, "\u2192")
    S = (0, -1, "\u2193")
    W = (-1, 0, "\u2190")

    def __init__(self, delta_x: int, delta_y: int, arrow: str) -> None:
        self.delta_x = delta_x
        self.delta_y = delta_y
        self.arrow = arrow

    def __str__(self) -> str:
        return self.arrow

    @staticmethod
    def get_all_actions() -> list["ActionGrid"]:
        return [ActionGrid.N, ActionGrid.E, ActionGrid.S, ActionGrid.W]

    @staticmethod
    def max_nof_actions() -> int:
        return len(ActionGrid.get_all_actions())

    @staticmethod
    def random() -> "ActionGrid":
        return random.choice(ActionGrid.get_all_actions())
