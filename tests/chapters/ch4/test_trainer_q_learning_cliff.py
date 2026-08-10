"""Translated from TestTrainerQLearningCliff.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch4\\TestTrainerQLearningCliff.java).

Trains a REAL Q-Learning agent on the Cliff Walk scenario for 1000
episodes (``AgentGridParametersFactoryCliff.produce_base()``,
high-learning-rate/high-exploration trainer params, the FIXED
``StartStateSupplierCliffLowerLeft`` -- not the runner's actual random
supplier -- matching the Java test exactly), then asserts specific
learned ``Q(s,a)`` values with tolerances. This is a genuine
convergence/correctness test, not a smoke test: because training uses
real (unseeded) epsilon-greedy exploration, the Java test itself uses
generous absolute tolerances (``LOW_TOL=2``, ``HIGH_TOL=3``) rather than
exact-value assertions -- preserved here exactly, per this agent's spec
("Use appropriate floating-point tolerances", "do not... widen
tolerances merely to hide translation errors").

Trained once per test module (mirrors Java's ``@BeforeAll static void
setUp()``) since training 1000 episodes per test would be wastefully
repeated otherwise.
"""
import dataclasses

import pytest

from src.chapters.ch4.domain.agent.agent_q_learning_grid import AgentQLearningGrid
from src.chapters.ch4.domain.trainer.trainer_one_step_td_q_learning import (
    TrainerOneStepTdQLearning,
)
from src.chapters.ch4.implem.cliff_walk.core.environment_cliff import EnvironmentCliff
from src.chapters.ch4.implem.cliff_walk.core.informer_cliff import InformerCliff
from src.chapters.ch4.implem.cliff_walk.factory.agent_grid_parameters_factory_cliff import (
    produce_base,
)
from src.chapters.ch4.implem.cliff_walk.factory.factory_environment_parameters_cliff import (
    produce,
)
from src.chapters.ch4.implem.cliff_walk.factory.trainer_parameters_factory_cliff import (
    produce_high_learning_rate_and_exploration,
)
from src.chapters.ch4.implem.cliff_walk.start_state_suppliers import (
    StartStateSupplierCliffLowerLeft,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies

LOW_TOL = 2
HIGH_TOL = 3
N_EPISODES = 1000


@pytest.fixture(scope="module")
def trained():
    env_params = produce()
    informer = InformerCliff.create(env_params)
    environment = EnvironmentCliff.of(env_params)
    agent_params_ql = produce_base()
    trainer_params = dataclasses.replace(
        produce_high_learning_rate_and_exploration(), n_episodes=N_EPISODES)
    start_state_supplier = StartStateSupplierCliffLowerLeft.create()
    dependencies = TrainerGridDependencies.of(
        AgentQLearningGrid.of(agent_params_ql, informer),
        environment, trainer_params, start_state_supplier, informer)
    trainer = TrainerOneStepTdQLearning.of(dependencies)
    trainer.train()
    return dependencies, trainer


def test_trained_executed_all_episodes_and_populated_the_agent_memory(trained):
    dependencies, trainer = trained
    n_episodes = dependencies.get_nof_episodes()
    n_tested_state_actions = dependencies.agent.get_number_of_items_in_memory()
    assert len(trainer.recorder.measures_list) == n_episodes
    assert n_tested_state_actions > 0


@pytest.mark.parametrize(
    "x, y, action, expected_value",
    [
        (0, 0, ActionGrid.E, -101.0),
        (10, 1, ActionGrid.S, 9.0),
        (9, 1, ActionGrid.S, -101.0),
        (2, 1, ActionGrid.S, -101.0),
    ],
)
def test_moving_to_a_terminal_state_learns_the_expected_value(trained, x, y, action, expected_value):
    dependencies, _trainer = trained
    agent = dependencies.agent
    assert agent.read(StateGrid.of(x, y), action) == pytest.approx(expected_value, abs=LOW_TOL)


@pytest.mark.parametrize(
    "x, y, action, expected_value",
    [
        (0, 0, ActionGrid.N, -2.0),
        (9, 1, ActionGrid.E, 8.0),
        (5, 2, ActionGrid.E, 3.0),  # 10-7
        (0, 2, ActionGrid.E, -2.0),  # 10-12
    ],
)
def test_moving_to_a_non_terminal_state_learns_the_expected_value(trained, x, y, action, expected_value):
    dependencies, _trainer = trained
    agent = dependencies.agent
    assert agent.read(StateGrid.of(x, y), action) == pytest.approx(expected_value, abs=HIGH_TOL)
