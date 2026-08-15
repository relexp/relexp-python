"""Preset bandit trainer parameters. Renamed from Java's
``FactoryTrainerParameters`` for symmetry with the cannon side's
``factory_trainer_parameters_cannon`` (both scenarios have one).
"""
from __future__ import annotations

from src.chapters.ch10.bandit.domain.trainer.trainer_parameters_bandit import TrainerParametersBandit


def for_test() -> TrainerParametersBandit:
    return TrainerParametersBandit(n_episodes=100, learning_rate=0.1)


def high_learning_rate_few_epis() -> TrainerParametersBandit:
    return TrainerParametersBandit(n_episodes=100, learning_rate=0.9)


def low_learning_rate_many_epis() -> TrainerParametersBandit:
    return TrainerParametersBandit(n_episodes=10_000, learning_rate=0.01)


def moderate_learning_rate_moderate_epis() -> TrainerParametersBandit:
    return TrainerParametersBandit(n_episodes=500, learning_rate=0.1)
