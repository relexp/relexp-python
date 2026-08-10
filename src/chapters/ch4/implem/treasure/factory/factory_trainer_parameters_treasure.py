"""Factory for Treasure Hunt trainer parameters.

The "little"/"much" exploration variants differ only in their
prob_random_action schedule; both use the same episode count.
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch4.implem.treasure.core.environment_treasure import EnvironmentTreasure
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters


def produce_many_episodes() -> TrainerGridParameters:
    return dataclasses.replace(
        TrainerGridParameters.new_default(),
        environment_name=EnvironmentTreasure.NAME,
        n_episodes=100_000,
    )


def produce_many_episodes_little_exploration() -> TrainerGridParameters:
    return dataclasses.replace(produce_many_episodes(), prob_random_action_start_and_end=(0.1, 0.01))


def produce_many_episodes_much_exploration() -> TrainerGridParameters:
    return dataclasses.replace(produce_many_episodes(), prob_random_action_start_and_end=(0.99, 0.01))
