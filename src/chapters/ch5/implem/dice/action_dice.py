"""The two dice-game actions: throw (add a random 1-6 to the running
sum) or stop (end the episode without adding anything).
"""
from __future__ import annotations

import random
from enum import Enum


class ActionDice(Enum):
    T = "T"
    S = "S"

    def increase_in_sum(self, sum_: int) -> int:
        return sum_ if self is ActionDice.T else 0

    def delta_count(self) -> int:
        return 1 if self is ActionDice.T else 0

    def is_stop_throwing(self) -> bool:
        return self is ActionDice.S

    @staticmethod
    def random() -> "ActionDice":
        return random.choice([ActionDice.T, ActionDice.S])
