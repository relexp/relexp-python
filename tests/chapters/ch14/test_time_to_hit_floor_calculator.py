"""Tests for chapters.ch14's ``BallHitFloorCalculator`` -- simulates the
ball forward with the paddle held ``STILL`` until it reaches the bottom,
used to compute the reduced ``(timeHit, deltaX)`` state.

Java reference: chapters.ch14.implem.pong_memory.BallHitFloorCalculator
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\implem\\pong_memory\\BallHitFloorCalculator.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestTimeToHitFloorCalculator.java.

Behavior to preserve (ch14-analysis.md section 2): repeatedly steps the
environment with ``ActionPong.STILL`` until ``FiniteState.is_ball_bottom``
becomes true, accumulating ``time_step`` each iteration; raises if
``time > settings.max_time()`` (an infinite-loop guard). Returns
``(time_hit, x_ball)`` where ``x_ball`` is the ball's landing x-position
(the paddle is irrelevant to this pure-physics calculation).

Assumed module paths: ``src/chapters/ch14/implem/pong_memory/ball_hit_floor_calculator.py``
(``BallHitFloorCalculator.of(environment, settings)``,
``.calculate(state) -> BallHitFloorResult``), ``src/chapters/ch14/implem/pong_memory/ball_hit_floor_result.py``
(``BallHitFloorResult(time_hit, x_ball)``).
"""
import math

import pytest

from src.chapters.ch14.factory.factory_pong_settings import create as create_pong_settings
from src.chapters.ch14.implem.pong.environment_pong import EnvironmentPong
from src.chapters.ch14.implem.pong.pos_xy import PosXy
from src.chapters.ch14.implem.pong.state_pong import StatePong
from src.chapters.ch14.implem.pong_memory.ball_hit_floor_calculator import BallHitFloorCalculator

HEAD_SOUTH = -math.pi / 2
HEAD_SOUTH_EAST = -math.pi / 4
HEAD_NORTH = math.pi / 2
STILL_FOR_A_WHILE = 0.5
TOL = 0.1


@pytest.fixture
def settings():
    return create_pong_settings()


@pytest.fixture
def calculator(settings):
    environment = EnvironmentPong.of(settings)
    return BallHitFloorCalculator.of(environment, settings)


def _state_ball_mid_paddle_mid(settings, y, heading):
    return StatePong.of(PosXy.of(settings.x_mid(), y), settings.x_mid(), heading, STILL_FOR_A_WHILE)


def test_ball_in_mid_top_head_south_returns_positive_time(calculator, settings):
    state = _state_ball_mid_paddle_mid(settings, settings.y_mid(), HEAD_SOUTH)
    time = calculator.calculate(state).time_hit
    assert time > 0


def test_heading_north_takes_more_time_than_heading_south(calculator, settings):
    state_n = _state_ball_mid_paddle_mid(settings, settings.y_mid(), HEAD_NORTH)
    res_n = calculator.calculate(state_n)
    state_s = _state_ball_mid_paddle_mid(settings, settings.y_mid(), HEAD_SOUTH)
    res_s = calculator.calculate(state_s)

    assert res_n.time_hit > res_s.time_hit
    assert res_n.x_ball == pytest.approx(settings.x_mid(), abs=TOL)
    assert res_s.x_ball == pytest.approx(settings.x_mid(), abs=TOL)


def test_heading_south_east_lands_right_of_x_mid(calculator, settings):
    state = _state_ball_mid_paddle_mid(settings, settings.y_mid(), HEAD_SOUTH_EAST)
    res = calculator.calculate(state)
    assert settings.x_mid() < res.x_ball


def test_heading_south_east_takes_more_time_than_straight_south(calculator, settings):
    state_se = _state_ball_mid_paddle_mid(settings, settings.y_mid(), HEAD_SOUTH_EAST)
    state_s = _state_ball_mid_paddle_mid(settings, settings.y_mid(), HEAD_SOUTH)
    res_se = calculator.calculate(state_se)
    res_s = calculator.calculate(state_s)
    assert res_se.time_hit > res_s.time_hit


def test_starting_higher_up_takes_more_time(calculator, settings):
    state = _state_ball_mid_paddle_mid(settings, settings.y_mid(), HEAD_SOUTH)
    time = calculator.calculate(state).time_hit
    state_higher = _state_ball_mid_paddle_mid(settings, settings.y_max_minus_half_radius_ball(), HEAD_SOUTH)
    time_longer = calculator.calculate(state_higher).time_hit
    assert time_longer > time
