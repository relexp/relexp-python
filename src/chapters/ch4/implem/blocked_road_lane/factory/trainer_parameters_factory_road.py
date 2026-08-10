"""Factory for Blocked Road Lane trainer parameters.

Java reference: chapters.ch4.implem.blocked_road_lane.factory.TrainerParametersFactoryRoad
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\blocked_road_lane\\factory\\
 TrainerParametersFactoryRoad.java)

``produce_low_learning_high_exploration`` keeps a CONSTANT low learning
rate (0.1 -> 0.1, start==end degenerates ``LogarithmicDecay`` to a
constant, same trick as chapter 3's learning rate -- ch4-analysis.md
section 4), while inheriting the high-exploration ``prob_random`` schedule
from ``produce_high_learning_rate_and_exploration``.
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch4.implem.blocked_road_lane.core.environment_road import EnvironmentRoad
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters


def produce_default() -> TrainerGridParameters:
    return dataclasses.replace(TrainerGridParameters.new_default(), environment_name=EnvironmentRoad.NAME)


def produce_high_learning_rate_and_exploration() -> TrainerGridParameters:
    return dataclasses.replace(
        produce_default(),
        learning_rate_start_and_end=(0.9, 0.1),
        prob_random_action_start_and_end=(0.9, 0.01),
    )


def produce_high_learning_low_exploration() -> TrainerGridParameters:
    return dataclasses.replace(
        produce_high_learning_rate_and_exploration(),
        prob_random_action_start_and_end=(0.1, 0.01),
    )


def produce_low_learning_high_exploration() -> TrainerGridParameters:
    return dataclasses.replace(
        produce_high_learning_rate_and_exploration(),
        learning_rate_start_and_end=(0.1, 0.1),
    )
