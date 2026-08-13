"""Tests for the new ``chapters.ch8.domain.agent.AgentParking``.

Java reference: chapters.ch8.domain.agent.core.AgentParking
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch8\\domain\\agent\\core\\AgentParking.java),
translated from TestAgentParking.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch8\\TestAgentParking.java).

``AgentMemoryFactory.create_mock`` fills memory such that ``ACCEPT``
(ordinal 1) always beats ``REJECT`` (ordinal 0) for the SAME fee/occupancy
combination (``getMockedValue = fee*n_occupied + action.ordinal``), so
``choose_action_no_exploration`` should return ``ACCEPT`` for every state
-- confirming the epsilon-greedy argmax reads memory correctly, not which
specific action a real trained agent would prefer.

Additional tests beyond the direct Java translation (ch8-analysis.md
section 6, "differential (average-reward) TD target" -- the chapter's
central algorithm, and section 10's argmax-tie-break ambiguity):

* ``test_fit_memory_uses_the_differential_sarsa_target`` -- pins the
  EXACT formula ``q_target = (reward - reward_average) + gamma *
  Q(state_new, action_new)``, fit via
  ``Q(s,a) <- Q(s,a) + learning_rate * clip(q_target - Q(s,a), ...)``.
  This is the single most important formula in the chapter: using
  ``Q(state, action)`` instead of ``Q(state_new, action_new)`` for
  bootstrapping (current-state-instead-of-next-state, a common
  translation error) or omitting the ``reward_average`` subtraction
  entirely would both silently turn this into ordinary Q-learning /
  vanilla Sarsa instead of differential Sarsa.
* ``test_choose_action_no_exploration_breaks_ties_in_favor_of_accept`` --
  pins the argmax tie-break Java leaves unspecified (section 10): with
  both actions at the SAME default value, this Python port
  deterministically prefers ``ACCEPT`` (first in
  ``ActionParking.all_actions()``).
"""
import dataclasses

import pytest

from src.chapters.ch8.domain.agent.agent_parking import AgentParking
from src.chapters.ch8.domain.agent.experience_parking import ExperienceParking
from src.chapters.ch8.domain.agent.state_action_parking import StateActionParking
from src.chapters.ch8.domain.environment import start_state_supplier
from src.chapters.ch8.domain.environment.action_parking import ActionParking
from src.chapters.ch8.domain.environment.fee_enum import FeeEnum
from src.chapters.ch8.domain.environment.state_parking import StateParking
from src.chapters.ch8.factory import agent_memory_factory, agent_parking_parameters_factory, parking_parameters_factory


@pytest.fixture
def parking_parameters():
    return parking_parameters_factory.for_test()


@pytest.fixture
def agent_parameters():
    return agent_parking_parameters_factory.for_test()


@pytest.fixture
def mocked_memory(parking_parameters):
    return agent_memory_factory.create_mock(parking_parameters)


@pytest.fixture
def agent_parking(agent_parameters, mocked_memory):
    agent = AgentParking.of(agent_parameters)
    agent.memory = mocked_memory
    return agent


def test_choose_action_with_exploration_returns_a_valid_action(agent_parking):
    state = StateParking.of_start(0, FeeEnum.NotCharging)
    chosen = agent_parking.choose_action(state, 0.5)
    assert chosen in ActionParking.all_actions()


def test_choose_action_no_exploration_prefers_accept_on_mocked_data(agent_parking, parking_parameters):
    state = start_state_supplier.random_occup_random_fee(parking_parameters)()
    assert agent_parking.choose_action_no_exploration(state) == ActionParking.ACCEPT


def test_choose_action_with_prob_random_zero_never_explores(agent_parking):
    """prob_random=0.0 must always fall through to the greedy branch --
    a wrong '<=' vs '<' comparison could occasionally leak a random pick."""
    state = StateParking.of_start(0, FeeEnum.NotCharging)
    for _ in range(20):
        assert agent_parking.choose_action(state, 0.0) == ActionParking.ACCEPT


def test_fit_memory_increases_value_for_positive_reward():
    agent_parameters = agent_parking_parameters_factory.for_test()
    agent = AgentParking.of(agent_parameters)
    exp = ExperienceParking(
        state=StateParking.of_start(0, FeeEnum.NotCharging),
        action=ActionParking.ACCEPT,
        reward=10.0,
        state_new=StateParking.of_start(1, FeeEnum.NotCharging),
        action_new=ActionParking.ACCEPT,
        reward_average=0.0,
        is_park=True,
        is_departing=False,
        is_terminal=False,
    )
    agent.fit_memory(exp, learning_rate=0.1)
    sa = StateActionParking.of(exp.state, exp.action)
    assert agent.memory.read(sa) > 0.0


def test_fit_memory_uses_the_differential_sarsa_target():
    """Builds a fresh agent, seeds Q(state_new, action_new) to a known
    nonzero value via a prior fit, then checks the SECOND fit's resulting
    Q(state, action) matches the exact differential-Sarsa formula by
    hand."""
    agent_parameters = dataclasses.replace(agent_parking_parameters_factory.for_test(), gamma=0.5, td_max=1000.0)
    agent = AgentParking.of(agent_parameters)

    state = StateParking.of_start(0, FeeEnum.NotCharging)
    action = ActionParking.ACCEPT
    state_new = StateParking.of_start(1, FeeEnum.Charging)
    action_new = ActionParking.REJECT

    # Seed Q(state_new, action_new) directly so the bootstrap target is known.
    sa_new = StateActionParking.of(state_new, action_new)
    agent.memory.write(sa_new, 4.0)

    reward = 10.0
    reward_average = 2.0
    exp = ExperienceParking(
        state=state, action=action, reward=reward, state_new=state_new, action_new=action_new,
        reward_average=reward_average, is_park=True, is_departing=False, is_terminal=False,
    )
    learning_rate = 0.2
    td_error = agent.fit_memory(exp, learning_rate)

    delta_reward = reward - reward_average  # 8.0
    q_target = delta_reward + agent_parameters.gamma * 4.0  # 8.0 + 0.5*4.0 = 10.0
    value_old = agent_parameters.default_value_state_action  # 0.0
    expected_err = q_target - value_old  # 10.0

    assert td_error == pytest.approx(expected_err)
    sa = StateActionParking.of(state, action)
    assert agent.memory.read(sa) == pytest.approx(value_old + learning_rate * expected_err)


def test_fit_memory_bootstraps_from_next_state_action_not_current():
    """RL-correctness regression: swapping Q(state_new, action_new) for
    Q(state, action) in the bootstrap term is a classic translation
    error. Seed the two state-actions to clearly DIFFERENT values and
    confirm only the next-state-action's value affects the target."""
    agent_parameters = dataclasses.replace(
        agent_parking_parameters_factory.for_test(), gamma=1.0, td_max=1000.0, default_value_state_action=0.0)
    agent = AgentParking.of(agent_parameters)

    state = StateParking.of_start(0, FeeEnum.NotCharging)
    action = ActionParking.ACCEPT
    state_new = StateParking.of_start(1, FeeEnum.NotCharging)
    action_new = ActionParking.ACCEPT

    agent.memory.write(StateActionParking.of(state, action), 999.0)  # current Q(s,a) -- must NOT be read for bootstrap
    agent.memory.write(StateActionParking.of(state_new, action_new), 1.0)  # Q(s',a') -- MUST be read for bootstrap

    exp = ExperienceParking(
        state=state, action=action, reward=0.0, state_new=state_new, action_new=action_new,
        reward_average=0.0, is_park=False, is_departing=False, is_terminal=False,
    )
    td_error = agent.fit_memory(exp, learning_rate=1.0)

    # q_target = (0 - 0) + 1.0*Q(s',a') = 1.0; err = q_target - value_old(s,a) = 1.0 - 999.0
    assert td_error == pytest.approx(1.0 - 999.0)


def test_choose_action_no_exploration_breaks_ties_in_favor_of_accept():
    """Both actions default to the same value (never-visited state) ->
    an exact tie. ch8-analysis.md section 10: unspecified in Java, pinned
    here to ACCEPT for this Python port (first in all_actions())."""
    agent_parameters = agent_parking_parameters_factory.for_test()
    agent = AgentParking.of(agent_parameters)
    never_visited_state = StateParking.of_start(3, FeeEnum.Charging)
    assert agent.choose_action_no_exploration(never_visited_state) == ActionParking.ACCEPT


def test_value_returns_q_of_the_greedy_action(agent_parking, parking_parameters):
    state = start_state_supplier.random_occup_random_fee(parking_parameters)()
    best_action = agent_parking.choose_action_no_exploration(state)
    sa = StateActionParking.of(state, best_action)
    assert agent_parking.value(state) == pytest.approx(agent_parking.memory.read(sa))
