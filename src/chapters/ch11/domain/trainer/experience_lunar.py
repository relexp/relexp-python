"""A single recorded environment transition: the state an action was
taken from, the action taken, and the resulting step return.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch11.domain.environment.state_lunar import StateLunar
from src.chapters.ch11.domain.environment.step_return_lunar import StepReturnLunar


@dataclass(frozen=True)
class ExperienceLunar:
    state: StateLunar
    action: float
    step_return: StepReturnLunar

    @staticmethod
    def of(state: StateLunar, action: float, step_return: StepReturnLunar) -> "ExperienceLunar":
        return ExperienceLunar(state, action, step_return)

    def reward(self) -> float:
        return self.step_return.reward

    def is_transition_to_terminal(self) -> bool:
        return self.step_return.is_terminal

    def is_transition_to_fail(self) -> bool:
        return self.step_return.is_fail

    def state_new(self) -> StateLunar:
        return self.step_return.state_new
