"""Preset ``TrainerParameters`` bundles."""
from __future__ import annotations

import dataclasses

from src.chapters.ch12.domain.inv_pendulum.trainer.trainer_parameters_pendulum import TrainerParameters


def create_for_test() -> TrainerParameters:
    return TrainerParameters(
        learning_rate_start_end=(0.1, 0.1),
        discount_factor=0.9999,
        n_episodes=100,
        prob_random_action_start_end=(0.1, 0.01),
        episodes_between_target_updates=20,
        size_mini_batch=32,
        size_mini_batch_nominal=32,
        max_size_replay_buffer=50_000,
    )


def create_for_trainer_test() -> TrainerParameters:
    return TrainerParameters(
        learning_rate_start_end=(0.01, 0.01),
        discount_factor=0.99,
        n_episodes=100,
        prob_random_action_start_end=(0.5, 0.001),
        episodes_between_target_updates=20,
        size_mini_batch=32,
        size_mini_batch_nominal=32,
        max_size_replay_buffer=50_000,
        min_max_reward=(-1.0, 1.0),
    )


def create_for_trainer_running(
        n_episodes: int, lr_pair: tuple[float, float], size_mini_batch: int,
) -> TrainerParameters:
    return dataclasses.replace(
        create_for_trainer_test(),
        n_episodes=n_episodes,
        prob_random_action_start_end=(0.5, 0.01),
        learning_rate_start_end=lr_pair,
        size_mini_batch=size_mini_batch,
    )
