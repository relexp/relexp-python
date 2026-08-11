"""Builds ``TrainerDependenciesMultiStep`` around the reused chapter-3
splitting-path environment, for each of the chapter's four splitting demos.

The "learn" variants override ``reward_move`` to a small per-step penalty
(``-1e-2``, default is ``0.0``) to encourage shorter paths under n-step
Sarsa, and re-specify ``valid_actions`` in a different order (``[N,S,E]``
vs. the default ``[N,E,S]``) -- same action SET, order only affects
``ActionSelectorGrid`` tie-breaking.
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce as produce_splitting_parameters,
)
from src.chapters.ch3.implem.environment_splitting_path import EnvironmentSplittingPath
from src.chapters.ch6.domain.trainer_dep.trainer_dependencies_multi_step import (
    TrainerDependenciesMultiStep,
    TrainerParametersMultiStepGrid,
)
from src.chapters.ch6.implem.factory.agent_factory import (
    create_splitting_best_action,
    create_splitting_random_action,
    learn_best_action_splitting,
)
from src.chapters.ch6.implem.splitting.start_state_supplier import (
    StartStateGridSupplierMostLeftSplitting,
)
from src.core.gridrl.action_grid import ActionGrid

REWARD_MOVE_SMALL_PEN = -1e-2
LR_END_FRACTION = 0.1
SMALL_PROB = 0.01
HIGH_PROB = 0.9
N_STEPS_MAX = 100


def given_optimal_policy_splitting(backup_horizon: int, n_episodes: int,
                                    learning_rate_start: float) -> TrainerDependenciesMultiStep:
    agent = create_splitting_best_action()
    grid_parameters = produce_splitting_parameters()
    environment = EnvironmentSplittingPath.of(grid_parameters)
    trainer_parameters = _trainer_parameters(backup_horizon, n_episodes, learning_rate_start)
    start_state_supplier = StartStateGridSupplierMostLeftSplitting.create()
    return TrainerDependenciesMultiStep.of(agent, environment, trainer_parameters, start_state_supplier)


def given_random_policy_splitting(backup_horizon: int, n_episodes: int,
                                   learning_rate_start: float) -> TrainerDependenciesMultiStep:
    agent = create_splitting_random_action()
    grid_parameters = produce_splitting_parameters()
    environment = EnvironmentSplittingPath.of(grid_parameters)
    trainer_parameters = _trainer_parameters(backup_horizon, n_episodes, learning_rate_start)
    start_state_supplier = StartStateGridSupplierMostLeftSplitting.create()
    return TrainerDependenciesMultiStep.of(agent, environment, trainer_parameters, start_state_supplier)


def learn_policy_splitting_after_epis(backup_horizon: int, n_episodes: int,
                                       learning_rate_start: float) -> TrainerDependenciesMultiStep:
    grid_parameters = dataclasses.replace(
        produce_splitting_parameters(),
        valid_actions=[ActionGrid.N, ActionGrid.S, ActionGrid.E],
        reward_move=REWARD_MOVE_SMALL_PEN,
    )
    agent = learn_best_action_splitting(grid_parameters)
    environment = EnvironmentSplittingPath.of(grid_parameters)
    trainer_parameters = _trainer_parameters(backup_horizon, n_episodes, learning_rate_start)
    start_state_supplier = StartStateGridSupplierMostLeftSplitting.create()
    return TrainerDependenciesMultiStep.of(agent, environment, trainer_parameters, start_state_supplier)


def learn_policy_splitting_during_epis(backup_horizon: int, n_episodes: int,
                                        learning_rate_start: float) -> TrainerDependenciesMultiStep:
    dependencies = learn_policy_splitting_after_epis(backup_horizon, n_episodes, learning_rate_start)
    trainer_parameters = dataclasses.replace(
        dependencies.trainer_parameters,
        prob_random_action_start_and_end=(HIGH_PROB, SMALL_PROB),
    )
    grid_parameters = dataclasses.replace(
        produce_splitting_parameters(),
        valid_actions=[ActionGrid.N, ActionGrid.S, ActionGrid.E],
        reward_move=REWARD_MOVE_SMALL_PEN,
    )
    return dataclasses.replace(
        dependencies,
        trainer_parameters=trainer_parameters,
        environment=EnvironmentSplittingPath.of(grid_parameters),
    )


def _trainer_parameters(backup_horizon: int, n_episodes: int,
                         learning_rate_start: float) -> TrainerParametersMultiStepGrid:
    return TrainerParametersMultiStepGrid(
        n_steps_max=N_STEPS_MAX,
        n_episodes=n_episodes,
        gamma=1.0,
        learning_rate_start_and_end=(learning_rate_start, learning_rate_start * LR_END_FRACTION),
        prob_random_action_start_and_end=(HIGH_PROB, SMALL_PROB),
        backup_horizon=backup_horizon,
    )
