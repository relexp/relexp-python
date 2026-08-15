"""The result of one bandit environment step: the reward received and
whether a coin was actually won.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StepReturnBandit:
    reward: float
    is_coin: bool

    @staticmethod
    def of(reward: float, is_coin: bool) -> "StepReturnBandit":
        return StepReturnBandit(reward, is_coin)
