"""Assembles the Blocked Road Lane runner's dependencies (4 trained variants).

All four derive from one base dependency via ``dataclasses.replace``. Note:
the "low learning" variant only swaps its ``trainer_parameters`` field, so
the actual learning-rate/prob-random schedule used during training still
comes from the shared, unrecomputed high-learning decay schedule.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from src.chapters.ch4.domain.agent.agent_q_learning_grid import AgentQLearningGrid
from src.chapters.ch4.domain.trainer.trainer_one_step_td_q_learning import (
    TrainerOneStepTdQLearning,
)
from src.chapters.ch4.implem.blocked_road_lane.core.environment_road import EnvironmentRoad
from src.chapters.ch4.implem.blocked_road_lane.core.informer_road_params import InformerRoadParams
from src.chapters.ch4.implem.blocked_road_lane.factory.agent_grid_parameters_factory_road import (
    produce_base as produce_agent_params_base,
    produce_disc_d9 as produce_agent_params_disc_d9,
)
from src.chapters.ch4.implem.blocked_road_lane.factory.factory_environment_parameters_road import (
    produce_road_fixed_fail_reward,
    produce_road_random_reward,
)
from src.chapters.ch4.implem.blocked_road_lane.factory.trainer_parameters_factory_road import (
    produce_high_learning_rate_and_exploration,
    produce_low_learning_high_exploration,
)
from src.chapters.ch4.implem.blocked_road_lane.start_state_suppliers import (
    StartStateSupplierRoadMostLeftAnyLane,
)
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies

N_EPISODES = 5_000


@dataclass
class Dependencies:
    ql_high_learning: TrainerGridDependencies
    ql_low_learning: TrainerGridDependencies
    ql_high_learning_disc_d9: TrainerGridDependencies
    ql_stochastic_fail_reward: TrainerGridDependencies


@dataclass
class Trainers:
    ql_high_learning: TrainerOneStepTdQLearning
    ql_low_learning: TrainerOneStepTdQLearning
    ql_high_learning_disc_d9: TrainerOneStepTdQLearning
    ql_stochastic_fail_reward: TrainerOneStepTdQLearning

    def train(self) -> None:
        self.ql_high_learning.train()
        self.ql_low_learning.train()
        self.ql_high_learning_disc_d9.train()
        self.ql_stochastic_fail_reward.train()


def produce_trainers(dependencies: Dependencies) -> Trainers:
    return Trainers(
        ql_high_learning=TrainerOneStepTdQLearning.of(dependencies.ql_high_learning),
        ql_low_learning=TrainerOneStepTdQLearning.of(dependencies.ql_low_learning),
        ql_high_learning_disc_d9=TrainerOneStepTdQLearning.of(dependencies.ql_high_learning_disc_d9),
        ql_stochastic_fail_reward=TrainerOneStepTdQLearning.of(dependencies.ql_stochastic_fail_reward),
    )


def produce_dependencies(n_episodes: int = N_EPISODES) -> Dependencies:
    env_params = produce_road_fixed_fail_reward()
    environment = EnvironmentRoad.of(env_params)
    env_params_stochastic = produce_road_random_reward()
    environment_stochastic = EnvironmentRoad.of(env_params_stochastic)
    informer = InformerRoadParams.create(env_params)
    agent_params_ql = produce_agent_params_base()
    agent_params_ql_disc_d9 = produce_agent_params_disc_d9()
    trainer_params_low_learn_high_exp = dataclasses.replace(
        produce_low_learning_high_exploration(), n_episodes=n_episodes)
    trainer_params_high_learn_high_exp = dataclasses.replace(
        produce_high_learning_rate_and_exploration(), n_episodes=n_episodes)
    start_state_supplier = StartStateSupplierRoadMostLeftAnyLane.create()

    base_dep = TrainerGridDependencies.of(
        AgentQLearningGrid.of(agent_params_ql, informer), environment,
        trainer_params_high_learn_high_exp, start_state_supplier, informer)

    return Dependencies(
        ql_high_learning=base_dep,
        ql_low_learning=dataclasses.replace(
            base_dep, trainer_parameters=trainer_params_low_learn_high_exp),
        ql_high_learning_disc_d9=dataclasses.replace(
            base_dep, agent=AgentQLearningGrid.of(agent_params_ql_disc_d9, informer)),
        ql_stochastic_fail_reward=dataclasses.replace(base_dep, environment=environment_stochastic),
    )
