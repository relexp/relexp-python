"""Assembles the Treasure Hunt runner's dependencies (low- vs. high-exploration).

Java reference: chapters.ch4.implem.treasure.factory.TreasureRunnerFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\treasure\\factory\\
 TreasureRunnerFactory.java)

Both trained variants use the SAME agent parameters (``produce_base()``);
only the TRAINER parameters differ (little vs. much exploration --
ch4-analysis.md section 6). Each variant is built via its own
``TrainerGridDependencies.of(...)`` call (not a wither off a shared base),
so each gets its own correctly-scoped learning-rate/prob-random decay
schedule.

``produce_dependencies`` accepts an overridable ``n_episodes`` (applied to
both trainer-parameter variants before ``.of(...)``), following the same
testability pattern as ``cliff_runner_factory.produce_dependencies``.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from src.chapters.ch4.domain.agent.agent_q_learning_grid import AgentQLearningGrid
from src.chapters.ch4.domain.trainer.trainer_one_step_td_q_learning import (
    TrainerOneStepTdQLearning,
)
from src.chapters.ch4.implem.treasure.core.environment_treasure import EnvironmentTreasure
from src.chapters.ch4.implem.treasure.core.informer_treasure import InformerTreasure
from src.chapters.ch4.implem.treasure.factory.environment_parameters_treasure_factory import (
    produce as produce_env_params,
)
from src.chapters.ch4.implem.treasure.factory.factory_agent_grid_parameters_treasure import (
    produce_base as produce_agent_params,
)
from src.chapters.ch4.implem.treasure.factory.factory_trainer_parameters_treasure import (
    produce_many_episodes_little_exploration,
    produce_many_episodes_much_exploration,
)
from src.chapters.ch4.implem.treasure.start_state_suppliers import (
    StartStateSupplierTreasureMostLeft,
)
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies

N_EPISODES = 100_000


@dataclass
class Dependencies:
    low_exploration: TrainerGridDependencies
    high_exploration: TrainerGridDependencies


@dataclass
class Trainers:
    low_exploration: TrainerOneStepTdQLearning
    high_exploration: TrainerOneStepTdQLearning

    def train(self) -> None:
        self.low_exploration.train()
        self.high_exploration.train()


def produce_trainers(dependencies: Dependencies) -> Trainers:
    return Trainers(
        low_exploration=TrainerOneStepTdQLearning.of(dependencies.low_exploration),
        high_exploration=TrainerOneStepTdQLearning.of(dependencies.high_exploration),
    )


def produce_dependencies(n_episodes: int = N_EPISODES) -> Dependencies:
    env_params = produce_env_params()
    informer = InformerTreasure.create(env_params)
    environment = EnvironmentTreasure.of(env_params)
    agent_param = produce_agent_params()
    trainer_params_low_exp = dataclasses.replace(
        produce_many_episodes_little_exploration(), n_episodes=n_episodes)
    trainer_params_high_exp = dataclasses.replace(
        produce_many_episodes_much_exploration(), n_episodes=n_episodes)
    start_state_supplier = StartStateSupplierTreasureMostLeft.create()

    low_exp_dep = TrainerGridDependencies.of(
        AgentQLearningGrid.of(agent_param, informer), environment,
        trainer_params_low_exp, start_state_supplier, informer)
    high_exp_dep = TrainerGridDependencies.of(
        AgentQLearningGrid.of(agent_param, informer), environment,
        trainer_params_high_exp, start_state_supplier, informer)

    return Dependencies(low_exploration=low_exp_dep, high_exploration=high_exp_dep)
