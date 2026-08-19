"""Tests for chapters.ch14's ``StatePong`` -- the full (Markovian) Pong
state, and its pure position-update helpers.

Java reference: chapters.ch14.implem.pong.StatePong
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\implem\\pong\\StatePong.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestStatePong.java.

Behavior to preserve (ch14-analysis.md section 2):

* ``new_pos_ball(vel, dt)`` / ``new_x_pos_paddle(action, dt)`` are PURE
  Euler-step helpers -- they return a NEW ``PosXy``, they do not mutate
  ``self`` (important since ``EnvironmentPong.step`` must never mutate
  its input state -- see ``test_environment_pong.py``'s
  ``test_step_does_not_mutate_input_state``).
* ``copy()`` makes an independent value copy (mutating derived values
  computed FROM the copy must not affect the original -- really a check
  that ``copy()`` doesn't alias any field, since the update helpers
  themselves are already pure).
* ``is_ok_pos_ball_and_paddle(settings)`` -- a validity check (ball
  within ``x_max``/``y_max``, paddle within
  ``x_max_minus_half_paddle``), used only by this test in the Java
  source.
* Equality/hash cover all fields (posBall, velocityBall, posPaddle,
  headingAngle, timeStill, finiteState).

Assumed module paths: ``src/chapters/ch14/implem/pong/state_pong.py``
(``StatePong.of(pos_ball, pos_paddle_x, heading_angle, t_still)`` -- the
4-arg convenience factory used by every other ch14 test file, velocity
defaults to ``VelocityXy.zero()``; ``StatePong.of(pos_ball,
velocity_ball, pos_paddle_x, heading_angle, t_still)`` -- the 5-arg
variant used directly by this file, per Java's overload of the same
name; ``StatePong.empty()``; ``.pos_ball``, ``.vel_ball``,
``.pos_paddle``, ``.heading_angle``, ``.time_still``, ``.finite_state``
attributes; ``.new_pos_ball(vel_ball, dt) -> PosXy``;
``.new_x_pos_paddle(action, dt) -> PosXy``; ``.copy() -> StatePong``;
``.is_ok_pos_ball_and_paddle(settings) -> bool``; ``StatePong.PADDLE_Y``
class constant, ``0.0``), ``src/chapters/ch14/implem/pong/pos_xy.py``
(``PosXy(x, y)``), ``src/chapters/ch14/implem/pong/velocity_xy.py``
(``VelocityXy.of(speed, angle)``), ``src/chapters/ch14/implem/pong/action_pong.py``
(``ActionPong.RIGHT`` etc.), ``src/chapters/ch14/factory/factory_pong_settings.py``.
"""
import pytest

from src.chapters.ch14.factory.factory_pong_settings import create as create_pong_settings
from src.chapters.ch14.implem.pong.action_pong import ActionPong
from src.chapters.ch14.implem.pong.pos_xy import PosXy
from src.chapters.ch14.implem.pong.state_pong import StatePong
from src.chapters.ch14.implem.pong.velocity_xy import VelocityXy

TOL = 1e-6


@pytest.fixture
def settings():
    return create_pong_settings()


def test_of_constructs_expected_fields_and_paddle_y_is_fixed(settings):
    pos_ball = PosXy.of(settings.x_min_plus_half_radius_ball(), settings.y_max_minus_half_radius_ball())
    velocity_ball = VelocityXy.of(3.0, 4.0)
    pos_paddle_x = settings.x_mid()
    heading_angle = 6.0
    t_still = 7.0

    state = StatePong.of(pos_ball, velocity_ball, pos_paddle_x, heading_angle, t_still)

    assert state.pos_ball == pos_ball
    assert state.vel_ball == velocity_ball
    assert state.pos_paddle == PosXy.of(pos_paddle_x, StatePong.PADDLE_Y)
    assert state.heading_angle == pytest.approx(heading_angle, abs=TOL)
    assert state.time_still == pytest.approx(t_still, abs=TOL)
    assert state.is_ok_pos_ball_and_paddle(settings) is True


def test_is_ok_pos_ball_and_paddle_false_when_ball_y_exceeds_bounds(settings):
    pos_ball = PosXy.of(1.0, settings.y_max() * 2)
    velocity_ball = VelocityXy.of(3.0, 4.0)
    state = StatePong.of(pos_ball, velocity_ball, 5.0, 6.0, 7.0)

    assert state.is_ok_pos_ball_and_paddle(settings) is False


def test_new_pos_ball_is_a_pure_euler_step(settings):
    pos_ball = PosXy.of(1.0, 2.0)
    velocity_ball = VelocityXy.of(3.0, 4.0)
    state = StatePong.of(pos_ball, velocity_ball, 0.0, 0.0, 0.0)
    dt = settings.time_step()

    new_pos_ball = state.new_pos_ball(velocity_ball, dt)

    assert new_pos_ball.x == pytest.approx(pos_ball.x + velocity_ball.x * dt, abs=TOL)
    assert new_pos_ball.y == pytest.approx(pos_ball.y + velocity_ball.y * dt, abs=TOL)


def test_new_x_pos_paddle_moves_by_action_speed_times_dt(settings):
    pos_paddle_x = 1.0
    action = ActionPong.RIGHT
    dt = settings.time_step()
    state = StatePong.of(PosXy.of(0.0, 0.0), VelocityXy.of(0.0, 0.0), pos_paddle_x, 0.0, 0.0)

    new_x_pos_paddle = state.new_x_pos_paddle(action, dt)

    assert new_x_pos_paddle.x == pytest.approx(pos_paddle_x + action.vel_paddle_x() * dt, abs=TOL)


def test_copy_produces_an_equal_state():
    pos_ball = PosXy.of(1.0, 2.0)
    velocity_ball = VelocityXy.of(3.0, 4.0)
    state = StatePong.of(pos_ball, velocity_ball, 5.0, 7.0, 8.0)

    copied = state.copy()

    assert copied.pos_ball == state.pos_ball
    assert copied.vel_ball == state.vel_ball
    assert copied.pos_paddle == state.pos_paddle
    assert copied.heading_angle == pytest.approx(state.heading_angle, abs=TOL)
    assert copied.time_still == pytest.approx(state.time_still, abs=TOL)
    assert copied.finite_state == state.finite_state


def test_copy_is_independent_deriving_new_values_from_the_copy_leaves_original_untouched(settings):
    pos_ball = PosXy.of(1.0, 2.0)
    velocity_ball = VelocityXy.of(3.0, 4.0)
    pos_paddle_x = 5.0
    state = StatePong.of(pos_ball, velocity_ball, pos_paddle_x, 7.0, 8.0)
    copied = state.copy()
    dt = settings.time_step()

    copied.new_pos_ball(VelocityXy.of(1.0, 1.0), 0.0)
    copied.new_x_pos_paddle(ActionPong.RIGHT, dt)

    assert state.pos_ball == pos_ball
    assert state.pos_paddle.x == pytest.approx(pos_paddle_x, abs=TOL)


def test_equals_true_for_states_with_identical_fields():
    pos_ball = PosXy.of(1.0, 2.0)
    velocity_ball = VelocityXy.of(3.0, 4.0)
    state1 = StatePong.of(pos_ball, velocity_ball, 5.0, 7.0, 8.0)
    state2 = StatePong.of(pos_ball, velocity_ball, 5.0, 7.0, 8.0)
    assert state1 == state2


def test_hash_equal_for_states_with_identical_fields():
    pos_ball = PosXy.of(1.0, 2.0)
    velocity_ball = VelocityXy.of(3.0, 4.0)
    state1 = StatePong.of(pos_ball, velocity_ball, 5.0, 7.0, 8.0)
    state2 = StatePong.of(pos_ball, velocity_ball, 5.0, 7.0, 8.0)
    assert hash(state1) == hash(state2)
