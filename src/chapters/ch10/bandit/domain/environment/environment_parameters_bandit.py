"""The bandit environment's coin-toss probabilities and payout."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvironmentParametersBandit:
    prob_coin_left_arm: float
    reward_coin: float

    @staticmethod
    def of(prob_coin_left_arm: float, reward_coin: float) -> "EnvironmentParametersBandit":
        return EnvironmentParametersBandit(prob_coin_left_arm, reward_coin)

    def prob_coin_right_arm(self) -> float:
        return 1 - self.prob_coin_left_arm
