"""The two moves available in chapter 5's 1-D random walk: step left (W)
or right (E).

``str(action)`` returns the arrow glyph, not the enum member name.
"""
from __future__ import annotations

import random
from enum import Enum


class ActionWalk(Enum):
    W = (-1, "←")
    E = (1, "→")

    def __init__(self, delta_x: int, arrow: str) -> None:
        self.delta_x = delta_x
        self.arrow = arrow

    def __str__(self) -> str:
        return self.arrow

    @staticmethod
    def get_all_actions() -> list["ActionWalk"]:
        return [ActionWalk.W, ActionWalk.E]

    @staticmethod
    def random() -> "ActionWalk":
        return random.choice(ActionWalk.get_all_actions())
