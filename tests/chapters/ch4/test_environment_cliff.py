"""Translated from TestEnvironmentCliff.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch4\\TestEnvironmentCliff.java).

Cliff Walk: an 11x4 corridor (x in [0,10], y in [0,3]); fail states along
row y=0 for x in [1,9] (the "cliff"); goal (terminal, non-fail) at
(10,0); no walls (InformerCliff.isWall always False, so off-grid moves
simply clip to bounds, per ch4-analysis.md section 6). Reward =
(terminal ? reward_at_terminal_pos(s_next) : 0) + reward_move, i.e. the
move penalty is charged EVERY step, unconditionally (unlike the Road
scenario -- see test_environment_road.py).
"""
import pytest

from src.chapters.ch4.implem.cliff_walk.core.environment_cliff import EnvironmentCliff
from src.chapters.ch4.implem.cliff_walk.factory.factory_environment_parameters_cliff import (
    produce,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@pytest.fixture
def parameters():
    return produce()


@pytest.fixture
def environment(parameters):
    return EnvironmentCliff.of(parameters)


def test_step_from_0_0_north_returns_a_valid_non_terminal_step(environment):
    sr = environment.step(StateGrid.of(0, 0), ActionGrid.N)
    assert sr is not None
    assert sr.s_next is not None
    assert sr.is_fail is False
    assert sr.is_terminal is False


def test_step_from_0_0_north_increases_y(environment):
    sr = environment.step(StateGrid.of(0, 0), ActionGrid.N)
    assert sr.s_next == StateGrid.of(0, 1)


def test_step_from_0_0_west_clips_to_the_same_position(environment):
    sr = environment.step(StateGrid.of(0, 0), ActionGrid.W)
    assert sr.s_next == StateGrid.of(0, 0)


def test_step_from_0_0_east_falls_off_the_cliff(environment, parameters):
    sr = environment.step(StateGrid.of(0, 0), ActionGrid.E)
    r_fail = environment.informer().reward_at_terminal_pos(StateGrid.of(1, 0))
    r_move = parameters.reward_move
    assert sr.reward == pytest.approx(r_fail + r_move)
    assert sr.is_terminal is True
    assert sr.is_fail is True


def test_step_from_10_1_south_reaches_the_goal(environment, parameters):
    sr = environment.step(StateGrid.of(10, 1), ActionGrid.S)
    r_goal = environment.informer().reward_at_terminal_pos(StateGrid.of(10, 0))
    r_move = parameters.reward_move
    assert sr.reward == pytest.approx(r_goal + r_move)
    assert sr.is_terminal is True
    assert sr.is_fail is False


def test_step_north_in_the_top_row_stays_at_the_same_position(environment, parameters):
    y_max = environment.informer().get_pos_y_min_max()[1]
    state = StateGrid.of(1, y_max)
    sr = environment.step(state, ActionGrid.N)
    assert sr.reward == pytest.approx(parameters.reward_move)
    assert sr.is_terminal is False
    assert sr.s_next == state


def test_environment_name(environment):
    assert environment.name() == "Cliff"
