"""Tests for the new ``core.gridrl.ExperienceGrid``.

Java reference: core.gridrl.ExperienceGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\ExperienceGrid.java)

Java is a ``record(state, action, stepReturn, Optional<ActionGrid>
actionNext)`` with ``ofSars`` (no next action -- used by Q-Learning's
episode loop) / ``ofSarsa`` (next action present -- used by Sarsa's
episode loop) factories, plus derived accessors: ``reward()`` ==
``stepReturn.reward()``, ``isTransitionToTerminal()`` ==
``stepReturn.isTerminal()``, ``isTransitionToFail()`` ==
``stepReturn.isFail()``, ``stateNext()`` == ``stepReturn.sNext()``,
``isActionNextPresent()`` == ``actionNext.isPresent()``.

Per ch4-analysis.md section 4: Python translates ``Optional<ActionGrid>``
as ``action_next: Optional[ActionGrid] = None``. No direct Java test
exists; added per this agent's spec ("state transitions... Q-value
updates"). This is a load-bearing distinction for RL correctness: building
a Sarsa experience via ``of_sars`` (missing ``action_next``) instead of
``of_sarsa`` is a translation bug, not a valid variant (ch4-analysis.md
section 6) -- see test_agent_sarsa_grid.py for the consuming-side check.
"""
import pytest

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.experience_grid import ExperienceGrid
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


@pytest.fixture
def sr_non_terminal():
    return StepReturnGrid.of_not_terminal(StateGrid.of(1, 0), reward=-1.0)


@pytest.fixture
def sr_terminal():
    return StepReturnGrid.of(StateGrid.of(2, 0), is_fail=False, is_terminal=True, reward=10.0)


@pytest.fixture
def sr_fail():
    return StepReturnGrid.of_terminal_fail(StateGrid.of(3, 0), reward=-100.0)


def test_of_sars_has_no_action_next(sr_non_terminal):
    e = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr_non_terminal)
    assert e.action_next is None
    assert e.is_action_next_present() is False


def test_of_sarsa_carries_the_next_action(sr_non_terminal):
    e = ExperienceGrid.of_sarsa(StateGrid.of(0, 0), ActionGrid.E, sr_non_terminal, ActionGrid.N)
    assert e.action_next == ActionGrid.N
    assert e.is_action_next_present() is True


def test_reward_delegates_to_step_return(sr_non_terminal):
    e = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr_non_terminal)
    assert e.reward() == pytest.approx(-1.0)


def test_state_next_delegates_to_step_return_s_next(sr_non_terminal):
    e = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr_non_terminal)
    assert e.state_next() == StateGrid.of(1, 0)


def test_is_transition_to_terminal_true_for_terminal_step_return(sr_terminal):
    e = ExperienceGrid.of_sars(StateGrid.of(1, 0), ActionGrid.S, sr_terminal)
    assert e.is_transition_to_terminal() is True
    assert e.is_transition_to_fail() is False


def test_is_transition_to_fail_true_for_fail_step_return(sr_fail):
    e = ExperienceGrid.of_sars(StateGrid.of(2, 0), ActionGrid.E, sr_fail)
    assert e.is_transition_to_fail() is True
    assert e.is_transition_to_terminal() is True  # every fail is also terminal


def test_is_transition_to_terminal_false_for_non_terminal_step_return(sr_non_terminal):
    e = ExperienceGrid.of_sars(StateGrid.of(0, 0), ActionGrid.E, sr_non_terminal)
    assert e.is_transition_to_terminal() is False
    assert e.is_transition_to_fail() is False


def test_state_and_action_are_the_originating_ones_not_the_next_ones(sr_non_terminal):
    """Catches a swap bug where `state`/`action` accidentally hold the
    NEXT state/action instead of the one the experience was taken from."""
    e = ExperienceGrid.of_sars(StateGrid.of(5, 5), ActionGrid.W, sr_non_terminal)
    assert e.state == StateGrid.of(5, 5)
    assert e.action == ActionGrid.W
    assert e.state_next() == StateGrid.of(1, 0)
