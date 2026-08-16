"""Default training-loop hyperparameters, with an ``of`` override for the
two fields swept by the runners (``n_steps_horizon``, ``n_episodes``).
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch11.domain.trainer.trainer_parameters_lunar import TrainerParameters

LEARNING_RATE_CRITIC = 1e-2
LEARNING_RATE_ACTOR = 1e-2


def new_default() -> TrainerParameters:
    return TrainerParameters(
        n_steps_max=100,
        n_episodes=5000,
        gamma=0.99,
        n_steps_horizon=5,
        learning_rate_critic=LEARNING_RATE_CRITIC,
        learning_rate_actor=LEARNING_RATE_ACTOR,
        n_fits=1,
    )


def of(step_horizon: int, n_episodes: int) -> TrainerParameters:
    return dataclasses.replace(new_default(), n_steps_horizon=step_horizon, n_episodes=n_episodes)
