"""Factory for Cliff Walk trainer parameters.

Java reference: chapters.ch4.implem.cliff_walk.factory.TrainerParametersFactoryCliff
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\cliff_walk\\factory\\
 TrainerParametersFactoryCliff.java)

Java's ``@With`` wither chain is translated as ``dataclasses.replace(...)``
per this codebase's established convention.
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch4.implem.cliff_walk.core.environment_cliff import EnvironmentCliff
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters


def produce_default() -> TrainerGridParameters:
    return dataclasses.replace(TrainerGridParameters.new_default(), environment_name=EnvironmentCliff.NAME)


def produce_few_episodes() -> TrainerGridParameters:
    return dataclasses.replace(produce_default(), n_episodes=1000)


def produce_many_episodes() -> TrainerGridParameters:
    return dataclasses.replace(produce_default(), n_episodes=5_000)


def produce_high_learning_rate_and_exploration() -> TrainerGridParameters:
    return dataclasses.replace(
        produce_few_episodes(),
        learning_rate_start_and_end=(0.9, 0.1),
        prob_random_action_start_and_end=(0.9, 0.01),
    )
