"""Tests for chapters.ch14's ``Planner`` comparing a normal-depth planner
against a SHALLOW variant of the same scenario -- the chapter's central
"a too-shallow planner misses good actions it should take" premise,
which the fitted long memory is meant to compensate for.

Java reference: chapters.ch14.domain.planner.Planner, translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestPlannerZeroShallowPlanner.java.

Behavior to preserve (ch14-analysis.md sections 3/6): with the ball far
LEFT and the paddle far RIGHT, a normal-depth planner (``max_depth=15``
via ``FactoryPlanningSettings.for_test()``) finds ``LEFT`` as part of its
best action sequence -- moving the paddle toward the ball is the only
way to survive. A ``max_depth=5`` SHALLOW variant of the exact same
scenario does NOT find ``LEFT`` in its best sequence: 5 steps of
``timeStep=0.1`` is too short a horizon to see that moving left
eventually pays off, so with no bootstrap value to extend the rollout
(``LongMemoryZero``), the shallow planner has no signal telling it
``LEFT`` is worthwhile. This is the direct, testable demonstration of why
chapter 14 adds a fitted long memory on top of a shallow planner.

Assumed module paths: ``src/chapters/ch14/factory/factory_planner.py``
(``for_test(calculator, trainer_settings)``, ``of(planning_settings,
calculator, trainer_settings)``), ``src/chapters/ch14/factory/factory_planning_settings.py``
(``for_test().with_max_depth(max_depth)``).
"""
import math

import pytest

from src.chapters.ch14.factory.factory_planner import for_test as planner_for_test, of as planner_of
from src.chapters.ch14.factory.factory_planning_settings import for_test as planning_settings_for_test
from src.chapters.ch14.factory.factory_pong_settings import create as create_pong_settings
from src.chapters.ch14.factory.factory_trainer_settings import for_running as trainer_settings_for_running
from src.chapters.ch14.implem.pong.action_pong import ActionPong
from src.chapters.ch14.implem.pong.environment_pong import EnvironmentPong
from src.chapters.ch14.implem.pong.pos_xy import PosXy
from src.chapters.ch14.implem.pong.state_pong import StatePong
from src.chapters.ch14.implem.pong_memory.ball_hit_floor_calculator import BallHitFloorCalculator
from src.chapters.ch14.implem.pong_memory.long_memory_zero import LongMemoryZero

HEAD_SOUTH = -math.pi / 2
STILL_FOR_A_WHILE = 0.5
MAX_DEPTH_SHALLOW_PLANNER = 5


@pytest.fixture
def env_settings():
    return create_pong_settings()


@pytest.fixture
def calculator(env_settings):
    environment = EnvironmentPong.of(env_settings)
    return BallHitFloorCalculator.of(environment, env_settings)


@pytest.fixture
def trainer_settings():
    return trainer_settings_for_running()


@pytest.fixture
def planner(calculator, trainer_settings):
    return planner_for_test(calculator, trainer_settings)


@pytest.fixture
def planner_shallow(calculator, trainer_settings):
    planning_settings = planning_settings_for_test().with_max_depth(MAX_DEPTH_SHALLOW_PLANNER)
    return planner_of(planning_settings, calculator, trainer_settings)


@pytest.fixture
def memory():
    return LongMemoryZero.create()


def _state_supplier(env_settings):
    return lambda: StatePong.of(
        PosXy.of(env_settings.x_min_plus_half_radius_ball(), env_settings.y_max_minus_half_radius_ball()),
        env_settings.x_max_minus_half_paddle(),  # paddle far right
        HEAD_SOUTH, STILL_FOR_A_WHILE)


def test_normal_depth_planner_finds_left_as_the_correct_action(planner, memory, env_settings):
    result = planner.plan(_state_supplier(env_settings), memory)
    assert result.is_some_rollouts_success() is True
    assert ActionPong.LEFT in result.actions


def test_shallow_planner_fails_to_find_left_too_short_a_horizon(planner_shallow, memory, env_settings):
    result_shallow = planner_shallow.plan(_state_supplier(env_settings), memory)
    assert ActionPong.LEFT not in result_shallow.actions
