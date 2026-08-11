"""Tests for ``implem.treasure.agent.AgentGridMultiStepTreasure``.

Java reference: chapters.ch6.implem.treasure.agent.AgentGridMultiStepTreasure
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\implem\\treasure\\agent\\AgentGridMultiStepTreasure.java)
Java test: TestAgentGridMultiStepTreasure.java

Structurally identical to ``AgentGridMultiStepLearnerPolicySplitting``
(epsilon-greedy selector + genuine per-(state,action) memory + Sarsa n-step
target), built from chapter 4's Treasure environment parameters instead of
chapter 3's splitting-path ones.

The Java test class itself carries a top-of-file TODO ("remove this test -
not using multi step for treasure") and marks its chained-bootstrap test
``@Disabled``. Per this agent's spec and ch6-analysis.md section 7/9 ("port
the ENABLED tests faithfully, and preserve... the @Disabled status...
rather than silently enabling it"), the chained-bootstrap case below is
kept as an explicitly ``pytest.mark.skip``-ed test (mirroring Java's
``@Disabled``, which still shows up in a JUnit report as a known, disabled
case rather than being silently absent) -- NOT ported as an active,
asserting test.
"""
import pytest

from src.chapters.ch6.domain.trainer_dep.multi_step_result import MultiStepResultGrid
from src.chapters.ch6.implem.factory.agent_factory import create_treasure
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid

STATE00 = StateGrid.of(0, 0)
STATE10 = StateGrid.of(1, 0)
LEARNING_RATE = 0.1
N_FITS = 1000
TOL = 0.1
ALWAYS_RANDOM = 1.0


def _fit_many_times(agent, msr, n_fits=N_FITS):
    for _ in range(n_fits):
        agent.fit(msr, LEARNING_RATE)


@pytest.fixture
def treasure_agent():
    return create_treasure()


def test_choose_action_only_ever_returns_a_valid_grid_action(treasure_agent):
    chosen = {treasure_agent.choose_action(STATE00, ALWAYS_RANDOM) for _ in range(100)}
    assert chosen <= {ActionGrid.N, ActionGrid.E, ActionGrid.S, ActionGrid.W}


def test_unfitted_read_is_zero(treasure_agent):
    assert treasure_agent.read(STATE00) == pytest.approx(0.0)


def test_fit_with_no_state_future_converges_to_the_target_and_becomes_the_best_action(treasure_agent):
    expected = 1.0
    action = ActionGrid.E
    msr = MultiStepResultGrid(state=STATE00, action=action, sum_rewards=expected, state_future=None)
    _fit_many_times(treasure_agent, msr)
    value = treasure_agent.read(STATE00)
    best_action = treasure_agent.choose_action_no_exploration(STATE00)
    assert value == pytest.approx(expected, abs=TOL)
    assert best_action == action


@pytest.mark.skip(
    reason="Java-disabled (TestAgentGridMultiStepTreasure.givenFittedStateFuture_whenRead_thenCorrect, "
           "@Disabled): the Java authors themselves marked this chained-bootstrap case as not "
           "trusted/relevant for the treasure agent (class-level TODO: 'not using multi step for "
           "treasure'). Preserved here as an explicit skip, matching Java's own disablement, "
           "rather than silently omitted or silently enabled as a passing assertion."
)
def test_fit_composes_bootstrapped_values_across_chained_fits(treasure_agent):
    action = ActionGrid.E
    msr10 = MultiStepResultGrid(state=STATE10, action=action, sum_rewards=1.0, state_future=None)
    _fit_many_times(treasure_agent, msr10)
    msr00 = MultiStepResultGrid(state=STATE00, action=action, sum_rewards=1.0, state_future=STATE10)
    _fit_many_times(treasure_agent, msr00)
    value = treasure_agent.read(STATE00)
    best_action = treasure_agent.choose_action_no_exploration(STATE00)
    assert value == pytest.approx(2.0, abs=TOL)
    assert best_action == action
