"""The two-armed bandit environment: a Bernoulli coin toss per arm, with
unseeded uniform randomness (no seeding anywhere in the Java source).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from src.chapters.ch10.bandit.domain.environment.action_bandit import ActionBandit
from src.chapters.ch10.bandit.domain.environment.environment_parameters_bandit import (
    EnvironmentParametersBandit,
)
from src.chapters.ch10.bandit.domain.environment.step_return_bandit import StepReturnBandit


@dataclass
class EnvironmentBandit:
    parameters: EnvironmentParametersBandit

    @staticmethod
    def of(parameters: EnvironmentParametersBandit) -> "EnvironmentBandit":
        return EnvironmentBandit(parameters)

    def step(self, action: ActionBandit) -> StepReturnBandit:
        is_left_arm = action == ActionBandit.LEFT
        prob = self.parameters.prob_coin_left_arm if is_left_arm else self.parameters.prob_coin_right_arm()
        is_coin = random.random() < prob
        reward = self.parameters.reward_coin if is_coin else 0.0
        return StepReturnBandit.of(reward, is_coin)
