"""The four compass-direction actions available in a grid environment.

Java reference: core.gridrl.ActionGrid, core.gridrl.GridActionProperties
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\ActionGrid.java,
 .../GridActionProperties.java)

Java models this as a 4-member enum, each wrapping a
``GridActionProperties(deltaX, deltaY, arrow)`` record. The idiomatic
Python translation is a single ``Enum`` whose members carry ``(delta_x,
delta_y, arrow)`` directly -- no separate properties class is warranted.

``str(action)`` mirrors Java's ``toString()`` override, which returns the
arrow symbol rather than the member name.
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
