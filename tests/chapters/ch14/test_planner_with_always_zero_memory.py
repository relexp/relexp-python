"""Tests for chapters.ch14's ``Planner`` -- the core two-phase
rollout-planning loop -- using ``LongMemoryZero`` (no bootstrap signal)
so that planning success/failure depends purely on whether a shallow
random rollout can find a saving action sequence from pure physics.

Java reference: chapters.ch14.domain.planner.Planner
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\domain\\planner\\Planner.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestPlannerWithAlwaysZeroMemory.java.

Behavior to preserve (ch14-analysis.md sections 2/6/10) -- the two-phase
retry logic is genuinely tested, load-bearing behavior:

* First try: generate/roll random action sequences until
  ``n_rollouts >= min_nof_iterations`` (a fixed ROLLOUT-COUNT budget, not
  time-based).
* If EVERY rollout in the first try failed (``is_all_rollouts_failed()``
  -- ALL of them, not just the best one), a SECOND try runs until a
  WALL-CLOCK time budget (``max_time_in_ms``) is exceeded, hoping to find
  ANY non-failing rollout; the returned status has
  ``is_second_rollout_try() == True`` in that case.
* ``BestRollout`` updates only on a STRICT ``>`` comparison -- ties favor
  the earlier-found rollout.
* ``return_best() > -100`` whenever some rollout succeeded (never as bad
  as a guaranteed fail, since ``pen_fail = -100``).

Per ch14-analysis.md section 10: these "doomed"/"crazy" scenarios'
outcomes depend on genuine (unseeded) randomness and, for the
second-try cases, on a real wall-clock time budget -- inherent to the
algorithm being tested, not a flaw in the test. If these prove flaky in
CI, the fix is a more generous ``max_time_in_ms``/``min_nof_iterations``
in ``FactoryPlanningSettings.for_test()``, never a weakened assertion
here.

Assumed module paths: ``src/chapters/ch14/domain/planner/planner.py``
(``Planner.create(action_selector, roller, settings)``,
``.plan(state_supplier, memory) -> PlanningStatus``),
``src/chapters/ch14/domain/planner/planning_status.py``
(``.n_rollouts``, ``.n_rollouts_succeeded()``, ``.return_best``,
``.actions``, ``.is_second_rollout_try``, ``.is_all_rollouts_failed()``,
``.is_some_rollouts_success()``), ``src/chapters/ch14/factory/factory_planner.py``
(``for_test(calculator, trainer_settings)``), ``src/chapters/ch14/factory/factory_state_pong.py``
(``FactoryStatePong.of(env_settings).doomed()``).
"""
import math

import pytest

from src.chapters.ch14.factory.factory_planner import for_test as planner_for_test
from src.chapters.ch14.factory.factory_pong_settings import create as create_pong_settings
from src.chapters.ch14.factory.factory_state_pong import FactoryStatePong
from src.chapters.ch14.factory.factory_trainer_settings import for_test as trainer_settings_for_test
from src.chapters.ch14.implem.pong.action_pong import ActionPong
from src.chapters.ch14.implem.pong.environment_pong import EnvironmentPong
from src.chapters.ch14.implem.pong.pos_xy import PosXy
from src.chapters.ch14.implem.pong.state_pong import StatePong
from src.chapters.ch14.implem.pong_memory.ball_hit_floor_calculator import BallHitFloorCalculator
from src.chapters.ch14.implem.pong_memory.long_memory_zero import LongMemoryZero
from src.chapters.ch14.implem.pong_memory.state_adapter_pong import state_long

HEAD_SOUTH = -math.pi / 2
STILL_FOR_A_WHILE = 0.5


@pytest.fixture
def env_settings():
    return create_pong_settings()


@pytest.fixture
def planner(env_settings):
    environment = EnvironmentPong.of(env_settings)
    calculator = BallHitFloorCalculator.of(environment, env_settings)
    trainer_settings = trainer_settings_for_test()
    return planner_for_test(calculator, trainer_settings)


@pytest.fixture
def memory():
    return LongMemoryZero.create()


def test_ball_mid_paddle_mid_succeeds_and_prefers_still(planner, memory, env_settings):
    state_supplier = lambda: StatePong.of(
        PosXy.of(env_settings.x_mid(), env_settings.y_mid()), env_settings.x_mid(), HEAD_SOUTH, STILL_FOR_A_WHILE)

    result = planner.plan(state_supplier, memory)

    assert result.n_rollouts > 0
    assert result.n_rollouts_succeeded() > 0
    assert result.return_best > -100
    assert ActionPong.STILL in result.actions


def test_ball_mid_paddle_right_succeeds_and_prefers_left(planner, memory, env_settings):
    state_supplier = lambda: StatePong.of(
        PosXy.of(env_settings.x_mid(), env_settings.y_max_minus_half_radius_ball()),
        env_settings.x_max_minus_half_paddle(),  # paddle far right
        HEAD_SOUTH, STILL_FOR_A_WHILE)

    result = planner.plan(state_supplier, memory)

    assert result.is_some_rollouts_success() is True
    assert result.is_second_rollout_try is False
    assert result.return_best > -100
    assert ActionPong.LEFT in result.actions


def test_ball_right_paddle_right_succeeds_and_prefers_still(planner, memory, env_settings):
    state_supplier = lambda: StatePong.of(
        PosXy.of(env_settings.y_max_minus_half_radius_ball(), env_settings.y_max_minus_half_radius_ball()),
        env_settings.x_max_minus_half_paddle(),  # paddle far right
        HEAD_SOUTH, STILL_FOR_A_WHILE)

    result = planner.plan(state_supplier, memory)

    assert result.is_some_rollouts_success() is True
    assert result.is_second_rollout_try is False
    assert result.return_best > -100
    assert ActionPong.STILL in result.actions


def test_ball_right_paddle_mid_succeeds_and_prefers_right(planner, memory, env_settings):
    state_supplier = lambda: StatePong.of(
        PosXy.of(env_settings.x_max_minus_half_radius_ball(), env_settings.y_max_minus_half_radius_ball()),
        env_settings.x_mid(),  # paddle mid
        HEAD_SOUTH, STILL_FOR_A_WHILE)

    result = planner.plan(state_supplier, memory)

    assert result.is_some_rollouts_success() is True
    assert result.is_second_rollout_try is False
    assert result.return_best > -100
    assert ActionPong.RIGHT in result.actions


def test_ball_right_y_mid_paddle_left_all_rollouts_fail_and_uses_second_try(planner, memory, env_settings):
    state_supplier = lambda: StatePong.of(
        PosXy.of(env_settings.x_max_minus_half_radius_ball(), env_settings.y_mid()),
        env_settings.x_min_plus_half_radius_ball(),  # paddle left
        HEAD_SOUTH, STILL_FOR_A_WHILE)

    result = planner.plan(state_supplier, memory)

    assert result.is_all_rollouts_failed() is True
    assert result.is_second_rollout_try is True


def test_doomed_state_all_rollouts_fail_and_uses_second_try(planner, memory, env_settings):
    factory = FactoryStatePong.of(env_settings)
    state_doomed = factory.doomed()
    state_supplier = lambda: state_doomed

    result = planner.plan(state_supplier, memory)

    assert result.is_all_rollouts_failed() is True
    assert result.is_second_rollout_try is True


def test_ball_left_y_mid_paddle_right_all_rollouts_fail_and_uses_second_try(planner, memory, env_settings):
    state_supplier = lambda: StatePong.of(
        PosXy.of(env_settings.x_min_plus_half_radius_ball(), env_settings.y_mid()),
        env_settings.x_max_minus_half_radius_ball(),  # paddle right
        HEAD_SOUTH, STILL_FOR_A_WHILE)

    result = planner.plan(state_supplier, memory)

    assert result.is_all_rollouts_failed() is True
    assert result.is_second_rollout_try is True


def test_crazy_geometry_does_not_exhaust_first_try(planner, memory):
    state_supplier = lambda: StatePong.of(
        PosXy.of(0.38, 0.8), 0.24, math.radians(-116.06), STILL_FOR_A_WHILE)

    result = planner.plan(state_supplier, memory)

    assert result.is_all_rollouts_failed() is False
    assert result.is_second_rollout_try is False


def test_crazy2_geometry_all_rollouts_fail_and_uses_second_try(planner, memory, env_settings):
    state = StatePong.of(PosXy.of(0.47, 0.53), 0.92, math.radians(-122.25), STILL_FOR_A_WHILE)
    environment = EnvironmentPong.of(env_settings)
    time_to_hit_calculator = BallHitFloorCalculator.of(environment, env_settings)
    reduced = state_long(time_to_hit_calculator, state)

    result = planner.plan(lambda: state, memory)

    assert reduced.time_hit < reduced.delta_x
    assert result.is_all_rollouts_failed() is True
    assert result.is_second_rollout_try is True


def test_ball_right_y_max_paddle_left_some_rollouts_succeed(planner, memory, env_settings):
    state_supplier = lambda: StatePong.of(
        PosXy.of(env_settings.x_max_minus_half_radius_ball(), env_settings.y_max_minus_half_radius_ball()),
        env_settings.x_min_plus_half_radius_ball(),  # paddle left
        HEAD_SOUTH, STILL_FOR_A_WHILE)

    result = planner.plan(state_supplier, memory)
    assert result.is_some_rollouts_success() is True


def test_ball_left_y_max_paddle_right_some_rollouts_succeed(planner, memory, env_settings):
    state_supplier = lambda: StatePong.of(
        PosXy.of(env_settings.x_min_plus_half_radius_ball(), env_settings.y_max_minus_half_radius_ball()),
        env_settings.x_max_minus_half_radius_ball(),  # paddle right
        HEAD_SOUTH, STILL_FOR_A_WHILE)

    result = planner.plan(state_supplier, memory)
    assert result.is_some_rollouts_success() is True
