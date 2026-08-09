"""Translated from TestSplittingPathPolicyRandom.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch3\\TestSplittingPathPolicyRandom.java).

``SplittingPathPolicyRandom`` is East everywhere except at the split
state (2,1), where it picks North or South with 50/50 probability (a
coin flip against a uniform [0,1) draw). Per ch3-analysis.md section 6/10
("no RNG seeding anywhere in ch3 Java code... tests... must use
set-membership/statistical assertions rather than exact-value
assertions"), this mirrors Java's own approach exactly: Java's
``givenPosSplit_whenStepping_thenCorrect`` asserts *set membership*
(``{(2,2), (2,0)}``) rather than a specific outcome, and never seeds the
RNG. This translation keeps that approach and adds a statistical check
(over many draws) that BOTH outcomes are reachable, to catch a
mistranslation that collapses the 50/50 choice into an always-North (or
always-South) bug -- a set-membership check alone would not catch a
"always pick N" bug on a single sample, only a "sometimes returns
something else entirely" bug.
"""
import pytest

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce,
)
from src.chapters.ch3.implem.environment_splitting_path import (
    EnvironmentSplittingPath,
)
from src.chapters.ch3.policies.splitting_path_policy import SplittingPathPolicyRandom
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid

NON_SPLIT_STATES = [
    StateGrid.of(0, 1), StateGrid.of(1, 1),
    StateGrid.of(2, 2), StateGrid.of(3, 2), StateGrid.of(4, 2),
    StateGrid.of(2, 0), StateGrid.of(3, 0), StateGrid.of(4, 0),
]


@pytest.fixture
def parameters():
    return produce()


@pytest.fixture
def environment(parameters):
    return EnvironmentSplittingPath.of(parameters)


@pytest.fixture
def policy(parameters):
    return SplittingPathPolicyRandom.of(parameters)


@pytest.mark.parametrize("state", NON_SPLIT_STATES)
def test_chooses_east_from_every_non_split_state(environment, policy, state):
    action = policy.choose_action(state)
    assert action == ActionGrid.E
    s_next = environment.step(state, action).s_next
    assert s_next == StateGrid.of(state.x + 1, state.y)


def test_split_state_result_is_north_or_south(environment, policy):
    s_next = environment.step(StateGrid.of(2, 1), policy.choose_action(StateGrid.of(2, 1))).s_next
    assert s_next in {StateGrid.of(2, 2), StateGrid.of(2, 0)}


def test_split_state_action_is_never_east_or_west(policy):
    for _ in range(50):
        assert policy.choose_action(StateGrid.of(2, 1)) in {ActionGrid.N, ActionGrid.S}


def test_split_state_choice_reaches_both_outcomes_over_many_draws(policy):
    outcomes = {policy.choose_action(StateGrid.of(2, 1)) for _ in range(200)}
    assert outcomes == {ActionGrid.N, ActionGrid.S}
