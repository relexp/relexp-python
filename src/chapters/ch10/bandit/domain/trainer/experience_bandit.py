"""One bandit-episode experience: the action taken and its step return."""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.bandit.domain.environment.action_bandit import ActionBandit
from src.chapters.ch10.bandit.domain.environment.step_return_bandit import StepReturnBandit


@dataclass(frozen=True)
class ExperienceBandit:
    action: ActionBandit
    step_return: StepReturnBandit

    @staticmethod
    def of(action: ActionBandit, step_return: StepReturnBandit) -> "ExperienceBandit":
        return ExperienceBandit(action, step_return)

    def reward(self) -> float:
        return self.step_return.reward
