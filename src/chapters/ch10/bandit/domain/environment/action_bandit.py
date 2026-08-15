"""The two-armed bandit's discrete action space."""
from __future__ import annotations

from enum import Enum


class ActionBandit(Enum):
    LEFT = 0
    RIGHT = 1

    @property
    def index(self) -> int:
        return self.value

    @staticmethod
    def from_index(index: int) -> "ActionBandit":
        for action in ActionBandit:
            if action.index == index:
                return action
        raise ValueError(f"Invalid index: {index}")
