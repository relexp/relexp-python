"""Tests for the chapter-3 grid layout factory.

Java reference: chapters.ch3.factory.EnvironmentParametersSplittingFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\factory\\EnvironmentParametersSplittingFactory.java)

No direct Java test exists for this factory (it's exercised indirectly by
TestEnvironmentSplittingPath/TestSplittingPathPolicy* via the environment
built on top of it). Per this agent's spec ("add small tests when
important behavior is insufficiently covered... especially state
transitions, terminal states"), this file directly pins down the grid
layout itself (ch3-analysis.md section 6), since a mistranslation here
(e.g. an off-by-one wall row, a swapped goal reward) would silently
corrupt every downstream test and the runner's plot without necessarily
failing any single higher-level assertion.

Grid layout to preserve exactly (6 cols x 3 rows, x in [0,5], y in
[0,2]):
* valid_actions restricted to {N, E, S} -- West is commented out in Java
  ("not possible").
* walls: all of row y=2 for x in [0,1]; all of row y=1 for x in [3,5];
  all of row y=0 for x in [0,1].
* split state: (2,1).
* goal (terminal, non-fail) states: (5,2) reward 1.0, (5,0) reward 0.0.
* no fail states.
* move reward 0.0 everywhere.
"""
import pytest

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@pytest.fixture
def parameters():
    return produce()


def test_grid_bounds(parameters):
    assert parameters.pos_x_min_max == (0, 5)
    assert parameters.pos_y_min_max == (0, 2)


def test_valid_actions_exclude_west(parameters):
    assert set(parameters.valid_actions) == {ActionGrid.N, ActionGrid.E, ActionGrid.S}


def test_wall_states_form_the_expected_corridor(parameters):
    expected_walls = (
        {StateGrid.of(x, 2) for x in (0, 1)}
        | {StateGrid.of(x, 1) for x in (3, 4, 5)}
        | {StateGrid.of(x, 0) for x in (0, 1)}
    )
    assert set(parameters.wall_states) == expected_walls


def test_split_state_is_2_1(parameters):
    assert set(parameters.split_state) == {StateGrid.of(2, 1)}


def test_states_except_split_excludes_walls_and_the_split_state(parameters):
    expected = {
        StateGrid.of(0, 1), StateGrid.of(1, 1),
        StateGrid.of(2, 2), StateGrid.of(3, 2), StateGrid.of(4, 2),
        StateGrid.of(2, 0), StateGrid.of(3, 0), StateGrid.of(4, 0),
    }
    assert set(parameters.states_except_split) == expected
    assert StateGrid.of(2, 1) not in parameters.states_except_split
    assert not (set(parameters.states_except_split) & set(parameters.wall_states))


def test_goal_states_are_terminal_non_fail(parameters):
    assert set(parameters.terminal_non_fail_states) == {StateGrid.of(5, 2), StateGrid.of(5, 0)}


def test_no_fail_states(parameters):
    assert set(parameters.fail_states) == set()


def test_reward_at_goal_pos_pays_one_at_5_2_and_zero_at_5_0(parameters):
    assert parameters.reward_at_goal_pos(StateGrid.of(5, 2)) == pytest.approx(1.0)
    assert parameters.reward_at_goal_pos(StateGrid.of(5, 0)) == pytest.approx(0.0)


def test_move_reward_is_zero(parameters):
    assert parameters.reward_move == pytest.approx(0.0)
