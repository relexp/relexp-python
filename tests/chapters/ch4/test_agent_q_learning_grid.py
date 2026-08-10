"""Tests for the new ``chapters.ch4.domain.agent.AgentQLearningGrid``.

Java reference: chapters.ch4.domain.agent.AgentQLearningGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch4\\domain\\agent\\AgentQLearningGrid.java)

    calculateValueTarget(e):
        qNextMax = memory.getValueOfBestAction(e.stateNext())
        return ValueCalculator.calculateTargetValue(
            e.isTransitionToTerminal(), e.reward(), qNextMax, agentParameters.discountFactor())

The defining Q-Learning trait (ch4-analysis.md section 6): OFF-POLICY --
bootstraps off ``max_a' Q(s',a')`` at the NEXT state, independent of
whatever action might actually be chosen next. No direct Java test
exists for this class (its behavior is exercised indirectly through
TestTrainerQLearningCliff/TestTrainersRoad's end-to-end convergence
assertions); added per this agent's spec ("Q-value updates... incorrect
max/argmax behavior") to pin the target computation in isolation, without
needing a full training run.
"""
import math

import pytest

from src.chapters.ch4.domain.agent.agent_q_learning_grid import AgentQLearningGrid
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.agent_grid_parameters import AgentGridParameters
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


class _FakeInformer:
    def get_valid_actions(self):
        return [ActionGrid.N, ActionGrid.E, ActionGrid.S, ActionGrid.W]


def _params(discount_factor=1.0, default_value=0.0, td_max=math.inf):
    return AgentGridParameters(
        environment_name="Fake", default_value_state_action=default_value,
        discount_factor=discount_factor, td_max=td_max,
    )


@pytest.fixture
def informer():
    return _FakeInformer()


def test_agent_parameters_property_returns_the_constructor_argument(informer):
    params = _params(discount_factor=0.9)
    agent = AgentQLearningGrid.of(params, informer)
    assert agent.agent_parameters == params


def test_choose_action_no_exploration_always_returns_the_greedy_action(informer):
    params = _params()
    agent = AgentQLearningGrid.of(params, informer)
    agent.fit_memory(
        ExperienceGrid.of_sars(
            StateGrid.of(0, 0), ActionGrid.E,
            StepReturnGrid.of(StateGrid.of(1, 0), is_fail=False, is_terminal=True, reward=10.0)),
        learning_rate=1.0,
    )
    for _ in range(10):
        assert agent.choose_action_no_exploration(StateGrid.of(0, 0)) == ActionGrid.E


def test_calculate_value_target_terminal_transition_ignores_the_bootstrap(informer):
    agent = AgentQLearningGrid.of(_params(discount_factor=1.0), informer)
    sr = StepReturnGrid.of(StateGrid.of(1, 0), is_fail=False, is_terminal=True, reward=10.0)
    e = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr)
    assert agent.calculate_value_target(e) == pytest.approx(10.0)


def test_calculate_value_target_bootstraps_off_the_max_over_next_state_actions(informer):
    """Pre-seed the next state with DIFFERENT values per action; the
    target must use the MAX, not e.g. the first action in iteration
    order or an arbitrary one."""
    agent = AgentQLearningGrid.of(_params(discount_factor=1.0, default_value=0.0), informer)
    agent.memory.write(StateActionGrid.of(StateGrid.of(1, 0), ActionGrid.N), 3.0)
    agent.memory.write(StateActionGrid.of(StateGrid.of(1, 0), ActionGrid.E), 9.0)  # the max
    agent.memory.write(StateActionGrid.of(StateGrid.of(1, 0), ActionGrid.S), 1.0)
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward=-1.0)
    e = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.W, sr)
    target = agent.calculate_value_target(e)
    assert target == pytest.approx(-1.0 + 1.0 * 9.0)  # reward + discount*max, NOT 3.0 or 1.0


def test_calculate_value_target_is_off_policy_independent_of_action_next(informer):
    """Even when the experience carries an action_next (e.g. built via
    of_sarsa, as a Sarsa-style trainer would), Q-Learning's target must
    still use the MAX over next-state actions, not the specific
    action_next -- this is what "off-policy" means concretely."""
    agent = AgentQLearningGrid.of(_params(discount_factor=1.0), informer)
    agent.memory.write(StateActionGrid.of(StateGrid.of(1, 0), ActionGrid.N), 3.0)  # action_next, NOT the max
    agent.memory.write(StateActionGrid.of(StateGrid.of(1, 0), ActionGrid.E), 9.0)  # the max
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward=0.0)
    e = ExperienceGrid.of_sarsa(StateGrid.of(0, 0), ActionGrid.W, sr, ActionGrid.N)
    assert agent.calculate_value_target(e) == pytest.approx(9.0)  # the max, not Q(s', N)=3.0


def test_calculate_value_target_discount_scales_only_the_bootstrap_term(informer):
    agent = AgentQLearningGrid.of(_params(discount_factor=0.5), informer)
    agent.memory.write(StateActionGrid.of(StateGrid.of(1, 0), ActionGrid.N), 10.0)
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward=2.0)
    e = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.N, sr)
    assert agent.calculate_value_target(e) == pytest.approx(7.0)  # 2.0 + 0.5*10.0


def test_fit_memory_writes_the_calculated_target_scaled_by_learning_rate(informer):
    agent = AgentQLearningGrid.of(_params(discount_factor=1.0, default_value=0.0), informer)
    sr = StepReturnGrid.of(StateGrid.of(1, 0), is_fail=False, is_terminal=True, reward=10.0)
    e = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr)
    agent.fit_memory(e, learning_rate=0.5)
    # target=10.0, old=0.0 -> new = 0.0 + 0.5*(10.0-0.0) = 5.0
    assert agent.read(StateGrid.of(0, 0), ActionGrid.E) == pytest.approx(5.0)


def test_read_value_is_the_max_over_valid_actions_in_that_state(informer):
    agent = AgentQLearningGrid.of(_params(default_value=0.0), informer)
    agent.memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.N), 4.0)
    agent.memory.write(StateActionGrid.of(StateGrid.of(0, 0), ActionGrid.E), 7.0)
    assert agent.read_value(StateGrid.of(0, 0)) == pytest.approx(7.0)


def test_get_number_of_items_in_memory_counts_distinct_fitted_state_actions(informer):
    agent = AgentQLearningGrid.of(_params(), informer)
    assert agent.get_number_of_items_in_memory() == 0
    sr = StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward=-1.0)
    agent.fit_memory(ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr), learning_rate=0.5)
    assert agent.get_number_of_items_in_memory() == 1
