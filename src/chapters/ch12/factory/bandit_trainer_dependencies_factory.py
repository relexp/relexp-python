"""Builds a fully-wired ``BanditTrainerDependencies``, with the
deliberately-seeded action-selection RNG (``random.Random(0)``, matching
Java's ``new Random(0)`` -- see ``bandit_trainer_dependencies.py``).
"""
from __future__ import annotations

import random

from src.chapters.ch10.bandit.domain.environment.environment_parameters_bandit import EnvironmentParametersBandit
from src.chapters.ch12.domain.bandit.environment.environment_bandit_wrapper import EnvironmentBanditWrapper
from src.chapters.ch12.domain.bandit.trainer.bandit_action_value_memory import BanditActionValueMemory
from src.chapters.ch12.domain.bandit.trainer.bandit_trainer_dependencies import BanditTrainerDependencies
from src.chapters.ch12.domain.bandit.trainer.bandit_trainer_parameters import BanditTrainerParameters


def produce(
        env_params: EnvironmentParametersBandit, trainer_params: BanditTrainerParameters,
) -> BanditTrainerDependencies:
    return BanditTrainerDependencies(
        memory=BanditActionValueMemory.create(trainer_params.learning_rate),
        environment=EnvironmentBanditWrapper.of(env_params),
        trainer_parameters=trainer_params,
        rand=random.Random(0),
    )
