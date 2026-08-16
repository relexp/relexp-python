"""The outcome of one environment step: the new state, fail/terminal
flags, and the reward earned for the transition.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.core.gadget.cond.counter import Counter


@dataclass(frozen=True)
class StepReturnLunar:
    state_new: Optional[StateLunar]
    is_fail: bool
    is_terminal: bool
    reward: float

    @staticmethod
    def of_not_fail_and_not_terminal() -> "StepReturnLunar":
        return StepReturnLunar(None, False, False, 0.0)

    @staticmethod
    def of_not_fail(state_new: StateLunar, is_terminal: bool, reward: float) -> "StepReturnLunar":
        return StepReturnLunar(state_new, False, is_terminal, reward)

    @staticmethod
    def of(state_new: StateLunar, is_fail: bool, is_terminal: bool, reward: float) -> "StepReturnLunar":
        return StepReturnLunar(state_new, is_fail, is_terminal, reward)

    def is_not_terminal_and_nof_steps_not_exceeded(self, counter: Counter) -> bool:
        return not self.is_terminal and not counter.is_exceeded()
