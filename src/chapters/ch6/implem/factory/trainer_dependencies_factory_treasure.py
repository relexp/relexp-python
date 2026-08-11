"""Builds ``TrainerDependenciesMultiStep`` around the reused chapter-4
Treasure environment, for the chapter's n-step Sarsa treasure demos.

Overrides chapter 4's default ``reward_at_fail_pos`` to ``0.0`` ("no
penalty for sarsa (on-policy learning)", per the Java source comment) and
``reward_move`` to a small per-step penalty (``-1e-2``, chapter 4's default
is ``-1.0``).
"""
from __future__ import annotations

import dataclasses

from src.chapters.ch4.implem.treasure.core.environment_treasure import EnvironmentTreasure
from src.chapters.ch4.implem.treasure.factory.environment_parameters_treasure_factory import (
    produce as produce_treasure_parameters,
)
from src.chapters.ch4.implem.treasure.start_state_suppliers import (
    StartStateSupplierTreasureMostLeft,
)
from src.chapters.ch6.domain.trainer_dep.trainer_dependencies_multi_step import (
    TrainerDependenciesMultiStep,
    TrainerParametersMultiStepGrid,
)
from src.chapters.ch6.implem.factory.agent_factory import create_treasure

REWARD_MOVE_SMALL_PEN = -1e-2
LR_END_FRACTION = 0.1
HIGH_PROB = 0.9
MODERATE_PROB = 0.1
N_STEPS_MAX = 100


def treasure(backup_horizon: int, n_episodes: int, learning_rate_start: float) -> TrainerDependenciesMultiStep:
    agent = create_treasure()
    parameters_treasure = dataclasses.replace(
        produce_treasure_parameters(),
        reward_at_fail_pos=0.0,
        reward_move=REWARD_MOVE_SMALL_PEN,
    )
    environment = EnvironmentTreasure.of(parameters_treasure)
    trainer_parameters = TrainerParametersMultiStepGrid(
        n_steps_max=N_STEPS_MAX,
        n_episodes=n_episodes,
        gamma=1.0,
        prob_random_action_start_and_end=(HIGH_PROB, MODERATE_PROB),
        learning_rate_start_and_end=(learning_rate_start, learning_rate_start * LR_END_FRACTION),
        backup_horizon=backup_horizon,
    )
    start_state_supplier = StartStateSupplierTreasureMostLeft.create()
    return TrainerDependenciesMultiStep.of(agent, environment, trainer_parameters, start_state_supplier)
