"""Tests for chapter 3's ``InformerSplitting``.

Java reference: chapters.ch3.implem.splitting_path_problem.InformerSplitting
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\implem\\splitting_path_problem\\InformerSplitting.java)

No direct Java test file targets ``InformerSplitting`` alone (it's
exercised indirectly through ``EnvironmentSplittingPath`` and the
policies in the Java test suite), but per this agent's spec ("add small
tests when important behavior is insufficiently covered... state
transitions... incorrect terminal states") this is worth testing
directly since it is the single source of truth for wall/terminal/valid
queries that both the environment and both policies depend on.

Notable behavior to preserve:
* ``reward_at_terminal_pos`` validates the state is terminal first (Java:
  ``validateTerminalState``, delegating to the shared
  ``InformerGridParamsI`` default) and raises if called on a non-terminal
  state.
* ``reward_at_terminal_pos`` returns 0 for FAIL states even before
  consulting ``reward_at_goal_pos`` (``isFail(state) ? 0 :
  rewardAtGoalPos.apply(state)``) -- moot for chapter 3 (no fail states
  exist) but the branch exists in Java and should be preserved for reuse
  by later chapters.
* ``is_at_split`` / ``get_all_states`` are chapter-3-specific additions
  (not part of the shared ``InformerGridParamsI`` interface) used by the
  policies and the random start-state supplier.
"""
import pytest

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce,
)
from src.chapters.ch3.implem.informer_splitting import InformerSplitting
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@pytest.fixture
def informer():
    return InformerSplitting.create(produce())


def test_environment_name(informer):
    assert informer.environment_name() == "SplittingPath"


def test_is_wall_true_for_wall_state_false_for_open_state(informer):
    assert informer.is_wall(StateGrid.of(0, 0)) is True
    assert informer.is_wall(StateGrid.of(2, 1)) is False


def test_is_terminal_non_fail_true_only_for_goal_states(informer):
    assert informer.is_terminal_non_fail(StateGrid.of(5, 2)) is True
    assert informer.is_terminal_non_fail(StateGrid.of(5, 0)) is True
    assert informer.is_terminal_non_fail(StateGrid.of(2, 1)) is False


def test_is_fail_always_false_for_this_chapter(informer):
    assert informer.is_fail(StateGrid.of(5, 2)) is False
    assert informer.is_fail(StateGrid.of(0, 0)) is False


def test_is_terminal_combines_terminal_non_fail_and_fail(informer):
    assert informer.is_terminal(StateGrid.of(5, 2)) is True
    assert informer.is_terminal(StateGrid.of(2, 1)) is False


def test_is_valid_state_within_and_outside_bounds(informer):
    assert informer.is_valid_state(StateGrid.of(0, 0)) is True
    assert informer.is_valid_state(StateGrid.of(5, 2)) is True
    assert informer.is_valid_state(StateGrid.of(6, 0)) is False
    assert informer.is_valid_state(StateGrid.of(0, -1)) is False


def test_is_valid_action_excludes_west(informer):
    assert informer.is_valid_action(ActionGrid.N) is True
    assert informer.is_valid_action(ActionGrid.E) is True
    assert informer.is_valid_action(ActionGrid.S) is True
    assert informer.is_valid_action(ActionGrid.W) is False


def test_reward_at_terminal_pos_pays_one_at_the_coin_goal(informer):
    assert informer.reward_at_terminal_pos(StateGrid.of(5, 2)) == pytest.approx(1.0)


def test_reward_at_terminal_pos_pays_zero_at_the_other_goal(informer):
    assert informer.reward_at_terminal_pos(StateGrid.of(5, 0)) == pytest.approx(0.0)


def test_reward_at_terminal_pos_raises_for_a_non_terminal_state(informer):
    with pytest.raises(ValueError):
        informer.reward_at_terminal_pos(StateGrid.of(2, 1))


def test_reward_move_is_zero(informer):
    assert informer.reward_move() == pytest.approx(0.0)


def test_xy_min_and_xy_max(informer):
    assert informer.xy_min() == (0, 0)
    assert informer.xy_max() == (5, 2)


def test_is_at_split_true_only_at_2_1(informer):
    assert informer.is_at_split(StateGrid.of(2, 1)) is True
    assert informer.is_at_split(StateGrid.of(2, 2)) is False


def test_get_all_states_is_states_except_split_plus_split(informer):
    all_states = informer.get_all_states()
    assert StateGrid.of(2, 1) in all_states  # the split state itself
    assert StateGrid.of(0, 1) in all_states
    assert len(all_states) == 9  # 8 statesExceptSplit + the split state
    # no wall or terminal state should be included
    assert StateGrid.of(0, 0) not in all_states
    assert StateGrid.of(5, 2) not in all_states
