"""NEW tests for chapters.ch14's ``StateAdapterPong`` -- the full-state ->
reduced-state ``(timeHit, deltaX)`` mapping used by the long memory.

Java reference: chapters.ch14.implem.pong_memory.StateAdapterPong
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\implem\\pong_memory\\StateAdapterPong.java).
No standalone Java test file exists for this class (its numeric ground
truth is exercised indirectly through ``TestMiniBatchAdapterPong``, see
``test_mini_batch_adapter_pong.py``); this file adds FOCUSED coverage per
ch14-analysis.md sections 2/6's explicit warning that this class's
``(timeHit, deltaX)`` dimension ORDER and the ABSOLUTE VALUE on
``deltaX`` are both easy, silent translation errors with real
consequences (the fitted RBF network's 2 input dimensions are
order-sensitive; a network trained with the axes swapped would silently
learn the wrong function).

Behavior to preserve:

* ``state_long(time_hit_calculator, state)``: ``delta_x = abs(hit_res.x_ball
  - state.pos_paddle.x)`` -- ALWAYS NON-NEGATIVE, direction-agnostic (the
  ball could land to the left OR right of the paddle; both produce the
  same magnitude).
* ``as_input``/``as_input_arr``: ``[time_hit, delta_x]``, in that exact
  order, matching ``MemorySettings.get_sigma_time_hit``/
  ``get_sigma_delta_x`` and the ``N_DIM=2`` kernel-grid construction
  order in ``LongMemoryRbf`` -- do NOT swap this ordering.

Assumed module paths: ``src/chapters/ch14/implem/pong_memory/state_adapter_pong.py``
(``as_input(state_long) -> list[float]``, ``as_input_arr(state_long) ->
list[float]`` (same values as ``as_input``, kept for structural parity
with the Java array/list distinction that Python collapses),
``state_long(time_hit_calculator, state) -> StateLongPong``),
``src/chapters/ch14/implem/pong/state_long_pong.py``
(``StateLongPong.of(time_hit, delta_x)`` with ``.time_hit``,
``.delta_x`` attributes), ``src/chapters/ch14/implem/pong_memory/ball_hit_floor_calculator.py``,
``src/chapters/ch14/factory/factory_state_pong.py``
(``FactoryStatePong.of(env_settings).mid_mid_south()`` /
``.mid_mid_north()`` -- fixed test states from the Java factory).
"""
import math

import pytest

from src.chapters.ch14.factory.factory_pong_settings import create as create_pong_settings
from src.chapters.ch14.factory.factory_state_pong import FactoryStatePong
from src.chapters.ch14.implem.pong.environment_pong import EnvironmentPong
from src.chapters.ch14.implem.pong.pos_xy import PosXy
from src.chapters.ch14.implem.pong.state_long_pong import StateLongPong
from src.chapters.ch14.implem.pong.state_pong import StatePong
from src.chapters.ch14.implem.pong_memory.ball_hit_floor_calculator import BallHitFloorCalculator
from src.chapters.ch14.implem.pong_memory.state_adapter_pong import as_input, as_input_arr, state_long

TOL = 0.1


@pytest.fixture
def env_settings():
    return create_pong_settings()


@pytest.fixture
def calculator(env_settings):
    environment = EnvironmentPong.of(env_settings)
    return BallHitFloorCalculator.of(environment, env_settings)


def test_as_input_orders_time_hit_before_delta_x():
    sl = StateLongPong.of(1.23, 4.56)
    assert as_input(sl) == pytest.approx([1.23, 4.56])


def test_as_input_arr_matches_as_input_ordering():
    sl = StateLongPong.of(1.23, 4.56)
    assert list(as_input_arr(sl)) == pytest.approx(as_input(sl))


def test_state_long_delta_x_is_non_negative_when_paddle_is_left_of_landing_spot(env_settings, calculator):
    state = StatePong.of(
        PosXy.of(env_settings.x_mid(), env_settings.y_mid()),
        env_settings.x_min_plus_half_paddle(),  # paddle far left of a centered ball
        -math.pi / 2,
        0.0)
    sl = state_long(calculator, state)
    assert sl.delta_x >= 0


def test_state_long_delta_x_is_non_negative_when_paddle_is_right_of_landing_spot(env_settings, calculator):
    state = StatePong.of(
        PosXy.of(env_settings.x_mid(), env_settings.y_mid()),
        env_settings.x_max_minus_half_paddle(),  # paddle far right of a centered ball
        -math.pi / 2,
        0.0)
    sl = state_long(calculator, state)
    assert sl.delta_x >= 0


def test_state_long_delta_x_has_equal_magnitude_regardless_of_paddle_side(env_settings, calculator):
    """The reduced state is direction-agnostic: a paddle equidistant on
    either side of the ball's predicted landing x should give the same
    delta_x magnitude."""
    state_south = StatePong.of(
        PosXy.of(env_settings.x_mid(), env_settings.y_mid()), env_settings.x_mid(), -math.pi / 2, 0.0)
    offset = 0.1

    state_left = StatePong.of(
        PosXy.of(env_settings.x_mid(), env_settings.y_mid()), env_settings.x_mid() - offset, -math.pi / 2, 0.0)
    state_right = StatePong.of(
        PosXy.of(env_settings.x_mid(), env_settings.y_mid()), env_settings.x_mid() + offset, -math.pi / 2, 0.0)

    sl_left = state_long(calculator, state_left)
    sl_right = state_long(calculator, state_right)

    assert sl_left.delta_x == pytest.approx(sl_right.delta_x, abs=TOL)
    del state_south


def test_state_long_mid_mid_north_matches_known_ground_truth(env_settings, calculator):
    """Reproduces the concrete numeric ground truth from
    TestMiniBatchAdapterPong.whenAdaptN_thenCorrect: a ball starting at
    (x_mid, y_mid) heading NORTH bounces off the top wall and takes
    ~1.5s to reach the bottom, landing back near x_mid (delta_x ~ 0 when
    the paddle is also at x_mid)."""
    factory = FactoryStatePong.of(env_settings)
    state = factory.mid_mid_north()

    sl = state_long(calculator, state)

    assert sl.time_hit == pytest.approx(1.5, abs=TOL)
    assert sl.delta_x == pytest.approx(0.0, abs=TOL)
