"""Tests for the ch6 splitting-path multi-step agents.

Java references:
* chapters.ch6.implem.splitting.agent.AgentGridMultiStepBestActionSplitting
* chapters.ch6.implem.splitting.agent.AgentGridMultiStepRandomActionSplitting
* chapters.ch6.implem.splitting.agent.AgentGridMultiStepLearnerPolicySplitting
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch6\\implem\\splitting\\agent\\)
Java test: TestAgentGridMultiStepSplitting.java (best-action agent only)

``AgentGridMultiStepBestActionSplitting``/``RandomActionSplitting`` are
FIXED (rule-based) policies, not learning agents -- they exist purely for
STATE PREDICTION (``TrainerStatePredictor``), never control. Both route
EVERY ``fit``/``read`` call through a fixed ``DUMMY_ACTION = E`` regardless
of the actual action involved, making the underlying state-action memory
behave as a plain state-VALUE memory (ch6-analysis.md section 6) -- this
dummy-action indirection must be preserved exactly, not "simplified" away,
so all four agents share one ``read(state[, action])`` / ``fit(msr, lr)``
shaped interface.

``AgentGridMultiStepLearnerPolicySplitting`` is the chapter's one genuine
LEARNING agent for splitting: epsilon-greedy action selection + a real
per-(state,action) memory. Its ``calculate_value_target`` is a genuine
n-step Sarsa target that bootstraps off ``Q(s', a')`` (the SARSA next
action carried on the multi-step result), NOT ``max_a' Q(s', a')`` --
and, per the chapter's documented asymmetry (ch6-analysis.md section 6),
applies NO explicit extra gamma power to the bootstrap term (all the
Java factories use gamma=1, so this is unobservable there, but the
formula itself -- ``sum_rewards + bootstrap`` with no ``gamma**n`` on the
bootstrap -- must be translated literally, not "fixed" to match
``ReturnCalculator``'s explicit ``gamma**n``, see
test_multi_step_memory_updater.py).
"""
import pytest

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce as produce_splitting_parameters,
)
from src.chapters.ch6.domain.trainer_dep.multi_step_result import MultiStepResultGrid
from src.chapters.ch6.implem.factory.agent_factory import (
    create_splitting_best_action,
    create_splitting_random_action,
    learn_best_action_splitting,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_action_grid import StateActionGrid
from src.core.gridrl.state_grid import StateGrid

STATE00 = StateGrid.of(0, 0)
STATE10 = StateGrid.of(1, 0)
LEARNING_RATE = 0.1
N_FITS = 1000
TOL = 0.1
PROB_RANDOM_DUMMY = 1.0


def _fit_many_times(agent, msr, n_fits=N_FITS):
    for _ in range(n_fits):
        agent.fit(msr, LEARNING_RATE)


# ---------------------------------------------------------------------------
# AgentGridMultiStepBestActionSplitting -- fixed rule-based policy
# ---------------------------------------------------------------------------


@pytest.fixture
def best_action_agent():
    return create_splitting_best_action()


def test_best_action_agent_chooses_east_away_from_the_split(best_action_agent):
    action = best_action_agent.choose_action(StateGrid.of(0, 1), PROB_RANDOM_DUMMY)
    assert action == ActionGrid.E


def test_best_action_agent_chooses_north_at_the_split(best_action_agent):
    action = best_action_agent.choose_action(StateGrid.of(2, 1), PROB_RANDOM_DUMMY)
    assert action == ActionGrid.N


def test_best_action_agent_unfitted_read_is_zero(best_action_agent):
    assert best_action_agent.read(STATE00) == pytest.approx(0.0)


def test_best_action_agent_converges_to_the_fitted_target_with_no_state_future(best_action_agent):
    expected = 1.0
    msr = MultiStepResultGrid(state=STATE00, action=ActionGrid.E, sum_rewards=expected, state_future=None)
    _fit_many_times(best_action_agent, msr)
    assert best_action_agent.read(STATE00) == pytest.approx(expected, abs=TOL)


def test_best_action_agent_composes_bootstrapped_values_across_chained_fits(best_action_agent):
    msr10 = MultiStepResultGrid(state=STATE10, action=ActionGrid.E, sum_rewards=1.0, state_future=None)
    _fit_many_times(best_action_agent, msr10)
    msr00 = MultiStepResultGrid(state=STATE00, action=ActionGrid.E, sum_rewards=1.0, state_future=STATE10)
    _fit_many_times(best_action_agent, msr00)
    assert best_action_agent.read(STATE00) == pytest.approx(2.0, abs=TOL)


def test_best_action_agent_ignores_the_action_argument_entirely(best_action_agent):
    """The dummy-action indirection: read(state, action) must return the
    SAME value regardless of which action is passed, since every write
    routes through the fixed DUMMY_ACTION=E key."""
    msr = MultiStepResultGrid(state=STATE00, action=ActionGrid.N, sum_rewards=1.0, state_future=None)
    _fit_many_times(best_action_agent, msr)
    value_via_state = best_action_agent.read(STATE00)
    value_via_n = best_action_agent.read(STATE00, ActionGrid.N)
    value_via_w = best_action_agent.read(STATE00, ActionGrid.W)
    assert value_via_n == pytest.approx(value_via_state)
    assert value_via_w == pytest.approx(value_via_state)


# ---------------------------------------------------------------------------
# AgentGridMultiStepRandomActionSplitting -- randomized only at the split
# ---------------------------------------------------------------------------


@pytest.fixture
def random_action_agent():
    return create_splitting_random_action()


def test_random_action_agent_always_chooses_east_away_from_the_split(random_action_agent):
    for _ in range(20):
        assert random_action_agent.choose_action(StateGrid.of(0, 1), PROB_RANDOM_DUMMY) == ActionGrid.E


def test_random_action_agent_randomizes_between_north_and_south_at_the_split(random_action_agent):
    actions = {random_action_agent.choose_action(StateGrid.of(2, 1), PROB_RANDOM_DUMMY) for _ in range(200)}
    assert actions == {ActionGrid.N, ActionGrid.S}


def test_random_action_agent_also_uses_the_dummy_action_memory_encoding(random_action_agent):
    msr = MultiStepResultGrid(state=STATE00, action=ActionGrid.S, sum_rewards=3.0, state_future=None)
    _fit_many_times(random_action_agent, msr)
    assert random_action_agent.read(STATE00, ActionGrid.S) == pytest.approx(
        random_action_agent.read(STATE00, ActionGrid.W)
    )


# ---------------------------------------------------------------------------
# AgentGridMultiStepLearnerPolicySplitting -- the genuine learning agent
# ---------------------------------------------------------------------------


@pytest.fixture
def learner_agent():
    return learn_best_action_splitting(produce_splitting_parameters())


def test_learner_agent_unfitted_read_is_zero(learner_agent):
    assert learner_agent.read(STATE00, ActionGrid.E) == pytest.approx(0.0)


def test_learner_agent_fit_writes_the_actual_action_not_a_dummy_action(learner_agent):
    """Unlike the fixed-policy agents, the learner's memory is genuinely
    keyed by (state, action) -- fitting action N must NOT be readable
    under action S."""
    msr = MultiStepResultGrid(state=STATE00, action=ActionGrid.N, sum_rewards=1.0, state_future=None)
    _fit_many_times(learner_agent, msr)
    assert learner_agent.read(STATE00, ActionGrid.N) == pytest.approx(1.0, abs=TOL)
    assert learner_agent.read(STATE00, ActionGrid.S) == pytest.approx(0.0, abs=TOL)


def test_learner_agent_calculate_value_target_bootstraps_off_the_carried_next_action():
    """SARSA target: sum_rewards + Q(s', a') where a' is the multi-step
    result's OWN action_future (the action actually taken next), not the
    greedy/best action at s' -- pre-seed two different action values at
    s' and confirm the target uses the one matching action_future."""
    agent = learn_best_action_splitting(produce_splitting_parameters())
    agent.get_memory().write(StateActionGrid.of(STATE10, ActionGrid.N), 5.0)
    agent.get_memory().write(StateActionGrid.of(STATE10, ActionGrid.E), 99.0)
    msr = MultiStepResultGrid(
        state=STATE00, action=ActionGrid.E, sum_rewards=1.0,
        state_future=STATE10, action_future=ActionGrid.N,
    )
    assert agent.calculate_value_target(msr) == pytest.approx(1.0 + 5.0)  # NOT 1.0 + 99.0


def test_learner_agent_calculate_value_target_with_no_state_future_is_just_sum_rewards():
    agent = learn_best_action_splitting(produce_splitting_parameters())
    msr = MultiStepResultGrid(state=STATE00, action=ActionGrid.E, sum_rewards=3.5, state_future=None)
    assert agent.calculate_value_target(msr) == pytest.approx(3.5)


def test_learner_agent_read_state_only_returns_the_greedy_actions_value(learner_agent):
    """``read(state)`` (no action argument) must return the value of
    whichever action ``choose_action_no_exploration`` would pick."""
    learner_agent.get_memory().write(StateActionGrid.of(STATE00, ActionGrid.E), 7.0)
    learner_agent.get_memory().write(StateActionGrid.of(STATE00, ActionGrid.N), 2.0)
    best_action = learner_agent.choose_action_no_exploration(STATE00)
    assert learner_agent.read(STATE00) == pytest.approx(learner_agent.read(STATE00, best_action))
    assert learner_agent.read(STATE00) == pytest.approx(7.0)
