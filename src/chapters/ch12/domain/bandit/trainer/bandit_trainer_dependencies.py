"""Bundles the bandit memory, environment, and trainer parameters, plus a
SEEDED ``random.Random`` used only for the 50/50 action-zero-or-one draw.
This RNG is deliberately seeded (unlike almost everything else in this
chapter) and is distinct from the bandit ENVIRONMENT's own unseeded
coin-flip randomness inherited from chapter 10.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from src.chapters.ch12.domain.bandit.environment.environment_bandit_wrapper import EnvironmentBanditWrapper
from src.chapters.ch12.domain.bandit.trainer.bandit_action_value_memory import BanditActionValueMemory
from src.chapters.ch12.domain.bandit.trainer.bandit_trainer_parameters import BanditTrainerParameters


@dataclass
class BanditTrainerDependencies:
    memory: BanditActionValueMemory
    environment: EnvironmentBanditWrapper
    trainer_parameters: BanditTrainerParameters
    rand: random.Random

    def is_time_to_log(self, epoch: int) -> bool:
        return epoch % self.trainer_parameters.n_epochs_between_logging == 0

    def get_predicted(self, input_row: list[list[float]]) -> list[list[float]]:
        return self.memory.predict(input_row)

    def get_value_of_action(self, action: int) -> float:
        return self.environment.step(action)

    def get_action_zero_or_one(self) -> int:
        return 0 if self.rand.random() < 0.5 else 1
