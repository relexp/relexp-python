"""One cannon-episode experience: the fired angle (radians) and its step
return.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.cannon.domain.environment.step_return_cannon import StepReturnCannon


@dataclass(frozen=True)
class ExperienceCannon:
    action: float
    step_return: StepReturnCannon

    @staticmethod
    def of(action: float, step_return: StepReturnCannon) -> "ExperienceCannon":
        return ExperienceCannon(action, step_return)

    def reward(self) -> float:
        return self.step_return.reward
