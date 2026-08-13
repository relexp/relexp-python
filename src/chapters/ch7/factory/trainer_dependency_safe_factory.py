"""Builds ``TrainerGridDependencies`` for chapter 7's safety-layer variants,
reusing chapter 4's unmodified Treasure environment and Q-Learning agent.

Both the learning-rate and exploration-probability schedules decay to
10% of their start value; the action-correction penalty is negative
(distinct from ``TrainerGridParameters.new_default()``'s core default of
``+1.0``).
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch4.domain.agent.agent_q_learning_grid import AgentQLearningGrid
from src.chapters.ch4.implem.treasure.core.environment_treasure import EnvironmentTreasure
from src.chapters.ch4.implem.treasure.core.informer_treasure import InformerTreasure
from src.chapters.ch4.implem.treasure.factory.environment_parameters_treasure_factory import (
    produce as produce_env_params,
)
from src.chapters.ch4.implem.treasure.start_state_suppliers import StartStateSupplierTreasureMostLeft
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters

K_PROB_END = 0.1
K_LEARNING_RATE_END = 0.1


def treasure_for_test() -> TrainerGridDependencies:
    return treasure(10, 0.9, 0.1)


def treasure(n_episodes: int, learning_rate_start: float, prob_rand_start: float) -> TrainerGridDependencies:
    env_params = produce_env_params()
    informer = InformerTreasure.create(env_params)
    environment = EnvironmentTreasure.of(env_params)
    start_state_supplier = StartStateSupplierTreasureMostLeft.create()

    return TrainerGridDependencies.of(
        AgentQLearningGrid.of(_agent_grid_parameters(), informer),
        environment,
        _trainer_grid_parameters(n_episodes, learning_rate_start, prob_rand_start),
        start_state_supplier,
        informer,
    )


def _agent_grid_parameters() -> AgentGridParameters:
    return AgentGridParameters(
        environment_name=EnvironmentTreasure.NAME,
        default_value_state_action=0.0,
        discount_factor=1.0,
        td_max=float("inf"),
    )


def _trainer_grid_parameters(n_episodes: int, learning_rate_start: float,
                              prob_rand_start: float) -> TrainerGridParameters:
    return dataclasses.replace(
        TrainerGridParameters.new_default(),
        environment_name=EnvironmentTreasure.NAME,
        penalty_action_correction=-1.0,
        n_steps_max=100,
        learning_rate_start_and_end=(learning_rate_start, learning_rate_start * K_LEARNING_RATE_END),
        prob_random_action_start_and_end=(prob_rand_start, prob_rand_start * K_PROB_END),
        n_episodes=n_episodes,
    )
