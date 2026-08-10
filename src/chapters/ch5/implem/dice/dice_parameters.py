"""Static rules for chapter 5's dice game: terminal (non-fail) once two
throws have happened, fail once the running sum exceeds 8.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch5.implem.dice.state_dice import StateDice


@dataclass(frozen=True)
class DiceParameters:
    @staticmethod
    def create() -> "DiceParameters":
        return DiceParameters()

    def is_terminal_non_fail(self, state: StateDice) -> bool:
        return state.count >= 2

    def is_fail(self, state: StateDice) -> bool:
        return state.sum > 8

    def min_score(self) -> int:
        return 1

    def max_score(self) -> int:
        return 6
