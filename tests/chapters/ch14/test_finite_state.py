"""Tests for chapters.ch14's ``FiniteState`` -- the geometric "health"
booleans (ball parallel to paddle, ball touching a vertical/horizontal
wall, ball hit the paddle) computed from a ball/paddle position pair.

Java reference: chapters.ch14.implem.pong.FiniteState
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\implem\\pong\\FiniteState.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestFiniteState.java.

Behavior to preserve (ch14-analysis.md section 2/6):

* ``is_ball_parallel_paddle``: ``abs(deltaX) < length_paddle / 2`` where
  ``deltaX = pos_ball.x - pos_paddle.x``.
* ``is_hit_vert``: ball touches the LEFT or RIGHT wall, using
  ``x_min_plus_half_radius_ball`` / ``x_max_minus_half_radius_ball``
  (i.e. HALF the ball radius as the touch margin -- not the full
  radius, see ``PongSettings.half_radius_ball``).
* ``is_ball_bottom``: ``pos_ball.y <= half_radius_ball`` (also HALF the
  ball radius, not the full radius).
* ``is_ball_hit_paddle = is_ball_bottom and is_ball_parallel_paddle``.
* ``is_hit_hor = is_ball_hit_paddle or ball touches the TOP wall``
  (``y >= y_max_minus_half_radius_ball``).
* ``is_ball_lost = is_ball_bottom and not is_ball_parallel_paddle``
  (reached the bottom but missed the paddle) -- not exercised by the
  ported Java test file directly but is a direct consequence of the same
  booleans, and is exercised indirectly via ``test_environment_pong.py``.

Assumed module paths: ``src/chapters/ch14/implem/pong/finite_state.py``
(``FiniteState.of(pos_ball, pos_paddle, settings) -> FiniteState`` with
attributes ``is_ball_parallel_paddle``, ``is_hit_vert``, ``is_hit_hor``,
``is_ball_hit_paddle``, ``is_ball_lost``, ``is_ball_bottom``;
``FiniteState.empty()`` -- all False),
``src/chapters/ch14/implem/pong/pos_xy.py`` (``PosXy(x, y)``),
``src/chapters/ch14/factory/factory_pong_settings.py``
(``create() -> PongSettings``, ch14-analysis.md section 2's fixed
physics config: ``x_max=1, y_max=1, radius_ball=0.01, length_paddle=0.2,
...``).
"""
from src.chapters.ch14.factory.factory_pong_settings import create as create_pong_settings
from src.chapters.ch14.implem.pong.finite_state import FiniteState
from src.chapters.ch14.implem.pong.pos_xy import PosXy


def _settings():
    return create_pong_settings()


def test_of_ball_away_from_walls_and_paddle_all_false():
    settings = _settings()
    x_mid = settings.x_mid()
    pos_paddle = PosXy.of(x_mid, 0)
    pos_ball = PosXy.of(settings.x_max() - settings.radius_ball() * 2, settings.y_max() / 2)

    finite_state = FiniteState.of(pos_ball, pos_paddle, settings)

    assert finite_state is not None
    assert finite_state.is_ball_parallel_paddle is False
    assert finite_state.is_hit_vert is False
    assert finite_state.is_hit_hor is False
    assert finite_state.is_ball_hit_paddle is False


def test_of_ball_x_matches_paddle_x_is_parallel_paddle_true():
    settings = _settings()
    x_mid = settings.x_mid()
    pos_paddle = PosXy.of(x_mid, 0)
    pos_ball = PosXy.of(x_mid, settings.y_max() / 2)

    finite_state = FiniteState.of(pos_ball, pos_paddle, settings)
    assert finite_state.is_ball_parallel_paddle is True


def test_of_ball_touching_right_wall_is_hit_vert_true():
    settings = _settings()
    pos_paddle = PosXy.of(settings.x_mid(), 0)
    pos_ball = PosXy.of(settings.x_max() + settings.radius_ball(), 0)

    finite_state = FiniteState.of(pos_ball, pos_paddle, settings)
    assert finite_state.is_hit_vert is True


def test_of_ball_at_bottom_center_is_hit_hor_true():
    settings = _settings()
    x_mid = settings.x_mid()
    pos_paddle = PosXy.of(x_mid, 0)
    pos_ball = PosXy.of(x_mid, -settings.radius_ball())

    finite_state = FiniteState.of(pos_ball, pos_paddle, settings)
    assert finite_state.is_hit_hor is True


def test_of_ball_at_bottom_center_is_ball_hit_paddle_true():
    settings = _settings()
    x_mid = settings.x_mid()
    pos_paddle = PosXy.of(x_mid, 0)
    pos_ball = PosXy.of(x_mid, -settings.radius_ball())

    finite_state = FiniteState.of(pos_ball, pos_paddle, settings)
    assert finite_state.is_ball_hit_paddle is True


def test_of_ball_at_bottom_away_from_paddle_is_ball_lost_true():
    """NEW: not in the Java test file directly, but a direct, important
    consequence of the same booleans -- pins the miss-vs-hit distinction
    that EnvironmentPong.step's isFail/isTerminal depend on entirely
    (ch14-analysis.md section 6, 'Terminal condition')."""
    settings = _settings()
    pos_paddle = PosXy.of(settings.x_min_plus_half_paddle(), 0)
    pos_ball = PosXy.of(settings.x_max_minus_half_radius_ball(), -settings.radius_ball())

    finite_state = FiniteState.of(pos_ball, pos_paddle, settings)
    assert finite_state.is_ball_bottom is True
    assert finite_state.is_ball_parallel_paddle is False
    assert finite_state.is_ball_lost is True
    assert finite_state.is_ball_hit_paddle is False
