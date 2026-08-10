"""Translated from TestEnvironmentRoad.java
(C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch4\\TestEnvironmentRoad.java).

Blocked Road Lane: a car whose x-position ALWAYS advances by 1 each step
regardless of the chosen action; y changes only via N (+1)/S (-1), then
clips to bounds; E leaves y unchanged. No walls (InformerRoadParams.isWall
always False).

The reward rule here is a GENUINE, scenario-specific difference from
Cliff/Treasure (ch4-analysis.md section 6):

    reward = (terminal ? reward_at_terminal_pos(s_next) : 0)
           + (is_moving_N_or_S ? reward_move : 0)

i.e. the move penalty is charged ONLY when changing lanes (N/S), never
when going straight (E) -- do not reuse a shared "reward = terminal +
unconditional move" helper for this scenario.
"""
import pytest

from src.chapters.ch4.implem.blocked_road_lane.core.environment_road import EnvironmentRoad
from src.chapters.ch4.implem.blocked_road_lane.core.informer_road_params import (
    InformerRoadParams,
)
from src.chapters.ch4.implem.blocked_road_lane.factory.factory_environment_parameters_road import (
    produce_road_fixed_fail_reward,
)
from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@pytest.fixture
def parameters():
    return produce_road_fixed_fail_reward()


@pytest.fixture
def environment(parameters):
    return EnvironmentRoad.of(parameters)


@pytest.fixture
def informer(parameters):
    return InformerRoadParams.create(parameters)


def test_step_from_0_0_east_returns_a_valid_non_terminal_step(environment):
    sr = environment.step(StateGrid.of(0, 0), ActionGrid.E)
    assert sr is not None
    assert sr.s_next is not None
    assert sr.is_fail is False
    assert sr.is_terminal is False


def test_step_east_advances_x_only(environment):
    sr = environment.step(StateGrid.of(0, 0), ActionGrid.E)
    assert sr.s_next.x == 1
    assert sr.s_next.y == 0


def test_step_north_advances_both_x_and_y(environment):
    sr = environment.step(StateGrid.of(0, 0), ActionGrid.N)
    assert sr.s_next.x == 1
    assert sr.s_next.y == 1


def test_step_to_terminal_state_going_straight_has_zero_reward(environment):
    """Confirms the road's conditional move-reward rule directly: reaching
    the goal by going STRAIGHT (E) charges no move penalty at all."""
    sr = environment.step(StateGrid.of(2, 0), ActionGrid.E)
    assert sr.reward == pytest.approx(0.0)
    assert sr.is_terminal is True


def test_step_to_fail_state_uses_the_sampled_fail_reward(environment, informer):
    sr = environment.step(StateGrid.of(2, 1), ActionGrid.E)
    assert sr.reward == pytest.approx(informer.reward_at_terminal_pos(StateGrid.of(3, 1)))
    assert sr.is_terminal is True
    assert sr.is_fail is True


def test_step_north_in_the_top_row_still_charges_the_move_reward(environment, informer):
    """Even though clipping keeps y unchanged, N/S is still a
    lane-change ATTEMPT -- the move reward must be charged (x still
    advances too, matching the environment's unconditional x-advance
    rule)."""
    state = StateGrid.of(1, 1)  # top row (y_max=1)
    sr = environment.step(state, ActionGrid.N)
    assert sr.reward == pytest.approx(informer.reward_move())
    assert sr.is_terminal is False
    assert sr.s_next == StateGrid.of(2, 1)


def test_environment_name(environment):
    assert environment.name() == "Road"
