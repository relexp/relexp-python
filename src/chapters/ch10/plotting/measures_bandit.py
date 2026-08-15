"""One training-step snapshot of the bandit trainer's observable quantities
(reward, action probabilities, grad-log values), the source data for every
bandit plot.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.bandit.domain.trainer.experience_bandit import ExperienceBandit


@dataclass(frozen=True)
class MeasuresBandit:
    sum_rewards: float
    prob_left: float
    prob_right: float
    grad_log_left: float
    grad_log_right: float

    @staticmethod
    def get_measures(
            experiences: list[ExperienceBandit],
            grad_log: list[float],
            prob_array: list[float],
    ) -> "MeasuresBandit":
        if len(experiences) != 1:
            raise ValueError("single experience in bandit problems")
        return MeasuresBandit(
            sum_rewards=experiences[0].step_return.reward,
            prob_left=prob_array[0],
            prob_right=prob_array[1],
            grad_log_left=grad_log[0],
            grad_log_right=grad_log[1],
        )
