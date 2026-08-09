"""Translated from TestSplittingPathPolicyOptimal.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch3\\TestSplittingPathPolicyOptimal.java).

``SplittingPathPolicyOptimal`` is deterministic: East everywhere except
North at the split state (2,1) -- East from N leads to the (5,2)
reward-1 coin goal via (2,2). Java's first test draws a state uniformly
at random from ``statesExceptSplit`` (via ``SetUtils.getAnyFromSet``) and
checks East is always chosen; since the policy is deterministic here,
this translation simply parametrizes over EVERY member of
``statesExceptSplit`` instead of sampling one at random -- strictly
stronger coverage of the same deterministic claim, without introducing
unseeded randomness into the test itself.
"""
import pytest

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce,
)
from src.chapters.ch3.implem.environment_splitting_path import (
    EnvironmentSplittingPath,
)
from src.chapters.ch3.policies.splitting_path_policy import SplittingPathPolicyOptimal
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@pytest.fixture
def parameters():
    return produce()


@pytest.fixture
def environment(parameters):
    return EnvironmentSplittingPath.of(parameters)


@pytest.fixture
def policy(parameters):
    return SplittingPathPolicyOptimal.of(parameters)


NON_SPLIT_STATES = [
    StateGrid.of(0, 1), StateGrid.of(1, 1),
    StateGrid.of(2, 2), StateGrid.of(3, 2), StateGrid.of(4, 2),
    StateGrid.of(2, 0), StateGrid.of(3, 0), StateGrid.of(4, 0),
]


@pytest.mark.parametrize("state", NON_SPLIT_STATES)
def test_chooses_east_from_every_non_split_state(environment, policy, state):
    action = policy.choose_action(state)
    assert action == ActionGrid.E
    s_next = environment.step(state, action).s_next
    assert s_next == StateGrid.of(state.x + 1, state.y)


def test_chooses_north_at_the_split_state(environment, policy):
    state = StateGrid.of(2, 1)
    action = policy.choose_action(state)
    assert action == ActionGrid.N
    s_next = environment.step(state, action).s_next
    assert s_next == StateGrid.of(2, 2)
