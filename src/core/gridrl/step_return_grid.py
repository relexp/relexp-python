"""The result of taking one step in a grid environment.

Java reference: core.gridrl.StepReturnGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\StepReturnGrid.java)

Java is a ``@Builder record(StateGrid sNext, boolean isFail, boolean
isTerminal, double reward)`` with three named factories. Translated as a
frozen dataclass with the same three factories, since environments build
these values directly rather than via a builder.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.gridrl.state_grid import StateGrid


@dataclass(frozen=True)
class StepReturnGrid:
    s_next: StateGrid
    reward: float
    is_fail: bool
    is_terminal: bool

    @staticmethod
    def of(s_next: StateGrid, is_fail: bool, is_terminal: bool, reward: float) -> "StepReturnGrid":
        return StepReturnGrid(s_next=s_next, reward=reward, is_fail=is_fail, is_terminal=is_terminal)

    @staticmethod
    def of_not_terminal(state_new: StateGrid, reward: float) -> "StepReturnGrid":
        return StepReturnGrid(s_next=state_new, reward=reward, is_fail=False, is_terminal=False)

    @staticmethod
    def of_terminal_fail(state_new: StateGrid, reward: float) -> "StepReturnGrid":
        return StepReturnGrid(s_next=state_new, reward=reward, is_fail=True, is_terminal=True)
