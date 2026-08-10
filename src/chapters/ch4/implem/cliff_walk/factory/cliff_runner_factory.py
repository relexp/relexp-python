"""Assembles the Cliff Walk runner's dependencies (Q-Learning vs. Sarsa).

Java reference: chapters.ch4.implem.cliff_walk.factory.CliffRunnerFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\implem\\cliff_walk\\factory\\
 CliffRunnerFactory.java)

Both variants share one base ``TrainerGridDependencies`` (book-scale
Sutton-style agent parameters, ``produce_many_episodes()`` trainer
parameters, the ``StartStateSupplierCliffXis0RandomY`` supplier actually
wired into the runner); the Sarsa variant is built via
``dataclasses.replace(base_dep, agent=...)`` -- Python's idiomatic
equivalent of Java's ``@With`` wither (``baseDep.withAgent(...)``), which
only swaps the ``agent`` field and leaves ``lr_and_prob_rand_decay``/
``counters``/``trainer_parameters`` shared with the Q-Learning variant
(harmless here, since only ``agent`` differs between the two).

``produce_dependencies`` accepts an overridable ``n_episodes`` (applied to
the trainer parameters BEFORE ``TrainerGridDependencies.of(...)`` builds
the derived learning-rate/prob-random decay schedules, so the schedule's
``time_end`` stays consistent with the actual episode count used) --
following ch3's ``evaluator_dependencies_factory.produce(n_fits)``
precedent, this keeps ``run/ch4/runner_trainers_cliff.py`` testable at
small scale while defaulting to the same book-scale value Java hard-codes
(``TrainerParametersFactoryCliff.produceManyEpisodes()`` = 5000).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from src.chapters.ch4.domain.agent.agent_q_learning_grid import AgentQLearningGrid
from src.chapters.ch4.domain.agent.agent_sarsa_grid import AgentSarsaGrid
from src.chapters.ch4.domain.trainer.trainer_one_step_td_q_learning import (
    TrainerOneStepTdQLearning,
)
from src.chapters.ch4.domain.trainer.trainer_one_step_td_sarsa import TrainerOneStepTdSarsa
from src.chapters.ch4.implem.cliff_walk.core.environment_cliff import EnvironmentCliff
from src.chapters.ch4.implem.cliff_walk.core.informer_cliff import InformerCliff
from src.chapters.ch4.implem.cliff_walk.factory.agent_grid_parameters_factory_cliff import sutton
from src.chapters.ch4.implem.cliff_walk.factory.factory_environment_parameters_cliff import produce
from src.chapters.ch4.implem.cliff_walk.factory.trainer_parameters_factory_cliff import (
    produce_many_episodes,
)
from src.chapters.ch4.implem.cliff_walk.start_state_suppliers import (
    StartStateSupplierCliffXis0RandomY,
)
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies

N_EPISODES = 5_000


@dataclass
class Dependencies:
    qlearning: TrainerGridDependencies
    sarsa: TrainerGridDependencies


@dataclass
class Trainers:
    qlearning: TrainerOneStepTdQLearning
    sarsa: TrainerOneStepTdSarsa

    def train(self) -> None:
        self.qlearning.train()
        self.sarsa.train()


def produce_trainers(dependencies: Dependencies) -> Trainers:
    return Trainers(
        qlearning=TrainerOneStepTdQLearning.of(dependencies.qlearning),
        sarsa=TrainerOneStepTdSarsa.of(dependencies.sarsa),
    )


def produce_dependencies(n_episodes: int = N_EPISODES) -> Dependencies:
    env_params = produce()
    informer = InformerCliff.create(env_params)
    environment = EnvironmentCliff.of(env_params)
    agent_params_ql = sutton()
    agent_params_sarsa = sutton()
    trainer_params = dataclasses.replace(produce_many_episodes(), n_episodes=n_episodes)
    start_state_supplier = StartStateSupplierCliffXis0RandomY.of(environment)

    base_dep = TrainerGridDependencies.of(
        AgentQLearningGrid.of(agent_params_ql, informer),
        environment, trainer_params, start_state_supplier, informer)

    return Dependencies(
        qlearning=base_dep,
        sarsa=dataclasses.replace(base_dep, agent=AgentSarsaGrid.of(agent_params_sarsa, informer)),
    )
