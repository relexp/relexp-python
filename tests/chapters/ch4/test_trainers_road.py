"""Translated from TestTrainersRoad.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch4\\TestTrainersRoad.java).

Trains REAL agents on the Road scenario for 100 episodes each: one
Q-Learning run (``TrainerOneStepTdQLearning``) and one nominally-"Sarsa"
run (``TrainerOneStepTdSarsa``), both using
``AgentGridParametersFactoryRoad.produce_base()`` /
``StartStateSupplierRoadMostLeftAnyLane`` / ``produceRoadFixedFailReward()``.

IMPORTANT, VERIFIED-AGAINST-JAVA-SOURCE QUIRK (ch4-analysis.md section 7):
Java's ``dependenciesSarsa`` is built with ``AgentQLearningGrid.of(...)``,
NOT ``AgentSarsaGrid.of(...)``, despite the variable/method naming
(``dependenciesSarsa``, ``trainerSarsa_...``). Only the TRAINER class
differs (``TrainerOneStepTdQLearning`` vs. ``TrainerOneStepTdSarsa``) --
the agent under both is Q-Learning. This is very likely an unintentional
Java test bug (copy-paste from the QL setup), but per CLAUDE.md the Java
reference is read-only and authoritative for *behavior*: this test
translates it LITERALLY (an ``AgentQLearningGrid`` driven by the Sarsa
trainer's episode loop, which builds Sarsa-shaped experiences via
``of_sarsa`` -- ``AgentQLearningGrid.calculate_value_target`` ignores
``action_next`` entirely since Q-Learning always bootstraps off the max,
so this combination is well-defined, just not "real Sarsa" in the RL
sense) rather than silently "fixing" it to use ``AgentSarsaGrid``, which
would test different, unvalidated-against-Java behavior. See
ch4-analysis.md sections 7 and 10 for the full discussion; flagged again
here so a future reader doesn't mistake this for a translation error.
"""
import dataclasses

import pytest

from src.chapters.ch4.domain.agent.agent_q_learning_grid import AgentQLearningGrid
from src.chapters.ch4.domain.trainer.trainer_one_step_td_q_learning import (
    TrainerOneStepTdQLearning,
)
from src.chapters.ch4.domain.trainer.trainer_one_step_td_sarsa import TrainerOneStepTdSarsa
from src.chapters.ch4.implem.blocked_road_lane.core.environment_road import EnvironmentRoad
from src.chapters.ch4.implem.blocked_road_lane.core.informer_road_params import (
    InformerRoadParams,
)
from src.chapters.ch4.implem.blocked_road_lane.factory.agent_grid_parameters_factory_road import (
    produce_base,
)
from src.chapters.ch4.implem.blocked_road_lane.factory.factory_environment_parameters_road import (
    produce_road_fixed_fail_reward,
)
from src.chapters.ch4.implem.blocked_road_lane.factory.trainer_parameters_factory_road import (
    produce_high_learning_low_exploration,
    produce_high_learning_rate_and_exploration,
)
from src.chapters.ch4.implem.blocked_road_lane.start_state_suppliers import (
    StartStateSupplierRoadMostLeftAnyLane,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies

LOW_TOL = 1
HIGH_TOL = 50


@pytest.fixture(scope="module")
def trained():
    env_params = produce_road_fixed_fail_reward()
    environment = EnvironmentRoad.of(env_params)
    agent_params = produce_base()
    trainer_params_ql = dataclasses.replace(produce_high_learning_rate_and_exploration(), n_episodes=100)
    trainer_params_sarsa = dataclasses.replace(produce_high_learning_low_exploration(), n_episodes=100)
    informer = InformerRoadParams.create(env_params)
    start_state_supplier = StartStateSupplierRoadMostLeftAnyLane.create()

    dependencies_ql = TrainerGridDependencies.of(
        AgentQLearningGrid.of(agent_params, informer),
        environment, trainer_params_ql, start_state_supplier, informer)
    # NOTE: AgentQLearningGrid here too -- see module docstring; this is a
    # literal translation of a real Java test quirk, not a typo.
    dependencies_sarsa = TrainerGridDependencies.of(
        AgentQLearningGrid.of(agent_params, informer),
        environment, trainer_params_sarsa, start_state_supplier, informer)

    trainer_ql = TrainerOneStepTdQLearning.of(dependencies_ql)
    trainer_sarsa = TrainerOneStepTdSarsa.of(dependencies_sarsa)
    trainer_ql.train()
    trainer_sarsa.train()
    return dependencies_ql, trainer_ql, dependencies_sarsa, trainer_sarsa


def test_ql_trained_executed_all_episodes_and_populated_the_agent_memory(trained):
    dependencies_ql, trainer_ql, _, _ = trained
    n_episodes = dependencies_ql.get_nof_episodes()
    n_tested_state_actions = dependencies_ql.agent.get_number_of_items_in_memory()
    assert len(trainer_ql.recorder.measures_list) == n_episodes
    assert n_tested_state_actions > 0


@pytest.mark.parametrize(
    "x, y, action, expected_value",
    [
        (0, 0, ActionGrid.E, 0.0),
        (0, 0, ActionGrid.N, -2.0),
        (0, 0, ActionGrid.S, -1.0),
        (2, 0, ActionGrid.E, 0.0),
    ],
)
def test_ql_non_fail_state_learns_the_expected_value(trained, x, y, action, expected_value):
    dependencies_ql, _, _, _ = trained
    agent = dependencies_ql.agent
    assert agent.read(StateGrid.of(x, y), action) == pytest.approx(expected_value, abs=LOW_TOL)


@pytest.mark.parametrize(
    "x, y, action, expected_value",
    [
        (2, 1, ActionGrid.E, -100.0),
        (2, 0, ActionGrid.N, -101.0),
    ],
)
def test_ql_fail_state_learns_the_expected_value(trained, x, y, action, expected_value):
    dependencies_ql, _, _, _ = trained
    agent = dependencies_ql.agent
    assert agent.read(StateGrid.of(x, y), action) == pytest.approx(expected_value, abs=HIGH_TOL)


@pytest.mark.parametrize(
    "x, y, expected_action",
    [
        (2, 1, ActionGrid.S),
        (2, 0, ActionGrid.E),
        (0, 0, ActionGrid.E),
        (1, 0, ActionGrid.E),
    ],
)
def test_ql_learns_the_expected_greedy_best_action(trained, x, y, expected_action):
    dependencies_ql, _, _, _ = trained
    agent = dependencies_ql.agent
    assert agent.choose_action_no_exploration(StateGrid.of(x, y)) == expected_action


def test_sarsa_trainer_trained_executed_all_episodes_and_populated_the_agent_memory(trained):
    _, _, dependencies_sarsa, trainer_sarsa = trained
    n_episodes = dependencies_sarsa.get_nof_episodes()
    n_tested_state_actions = dependencies_sarsa.agent.get_number_of_items_in_memory()
    assert len(trainer_sarsa.recorder.measures_list) == n_episodes
    assert n_tested_state_actions > 0


@pytest.mark.parametrize(
    "x, y, action, expected_value",
    [
        (0, 0, ActionGrid.E, 0.0),
        (0, 0, ActionGrid.N, -2.0),
        (0, 0, ActionGrid.S, -1.0),
        (2, 0, ActionGrid.E, 0.0),
    ],
)
def test_sarsa_trainer_non_fail_state_learns_the_expected_value(trained, x, y, action, expected_value):
    _, _, dependencies_sarsa, _ = trained
    agent = dependencies_sarsa.agent
    assert agent.read(StateGrid.of(x, y), action) == pytest.approx(expected_value, abs=HIGH_TOL)


@pytest.mark.parametrize(
    "x, y, action, expected_value",
    [
        (2, 1, ActionGrid.E, -100.0),
        (2, 0, ActionGrid.N, -100.0),
    ],
)
def test_sarsa_trainer_fail_state_learns_the_expected_value(trained, x, y, action, expected_value):
    _, _, dependencies_sarsa, _ = trained
    agent = dependencies_sarsa.agent
    assert agent.read(StateGrid.of(x, y), action) == pytest.approx(expected_value, abs=HIGH_TOL)


@pytest.mark.parametrize(
    "x, y, expected_action",
    [
        (2, 1, ActionGrid.S),
        (2, 0, ActionGrid.E),
    ],
)
def test_sarsa_trainer_learns_the_expected_greedy_best_action(trained, x, y, expected_action):
    """Java comments out the (0,0)/(1,0) cases here ('may fail') -- only
    these two are asserted, preserved exactly."""
    _, _, dependencies_sarsa, _ = trained
    agent = dependencies_sarsa.agent
    assert agent.choose_action_no_exploration(StateGrid.of(x, y)) == expected_action
