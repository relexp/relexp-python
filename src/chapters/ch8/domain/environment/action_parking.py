"""The two actions available to the parking agent. Carries ``(ordinal,
symbol, letter)`` per member, mirroring ``src/core/gridrl/action_grid.py``'s
convention. ``all_actions()`` deliberately lists ``ACCEPT`` before
``REJECT`` (matching Java) even though ``REJECT``'s ordinal is lower --
this ordering also fixes the argmax tie-break in
``AgentParking.choose_action_no_exploration`` (unspecified in Java) to
prefer ``ACCEPT`` on an exact tie.
"""
from __future__ import annotations

import random
from enum import Enum


class ActionParking(Enum):
    REJECT = (0, "❌", "R")
    ACCEPT = (1, "✅", "A")

    def __init__(self, ordinal: int, symbol: str, letter: str) -> None:
        self.ordinal = ordinal
        self.symbol = symbol
        self.letter = letter

    def __str__(self) -> str:
        return self.symbol

    @staticmethod
    def all_actions() -> list["ActionParking"]:
        return [ActionParking.ACCEPT, ActionParking.REJECT]

    @staticmethod
    def max_nof_actions() -> int:
        return len(ActionParking.all_actions())

    @staticmethod
    def random() -> "ActionParking":
        return random.choice(ActionParking.all_actions())
