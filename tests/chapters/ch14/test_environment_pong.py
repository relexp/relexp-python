"""Tests for chapters.ch14's ``EnvironmentPong`` -- the Pong physics
step. Merges Java's ``TestEnvironmentPong1`` and ``TestEnvironmentPong2``
into one file per ch14-analysis.md section 9's suggested layout.

Java references: chapters.ch14.implem.pong.EnvironmentPong
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\implem\\pong\\EnvironmentPong.java),
translated from
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestEnvironmentPong1.java
and
C:\\JavaCode\\relexp-java\\src\\test\\java\\chapters\\ch14\\TestEnvironmentPong2.java.

Behavior to preserve -- this is the single most detail-sensitive part of
the chapter (ch14-analysis.md sections 2/6), exact step order:

1. Paddle moves and is clipped FIRST (``new_x_pos_paddle`` then clip to
   ``[half_paddle_length, x_max_minus_half_paddle]``).
2. The wall/paddle-hit check that decides ball reflection
   (``fs_before``) uses the OLD (pre-step) ball position together with
   the NEW (already-moved) paddle position.
3. The ball's new heading is derived from ``fs_before``: no hit ->
   unchanged; corner (vert+horiz) -> ``psi + pi``; vertical only ->
   ``pi - psi``; horizontal only (incl. paddle hit) -> ``-psi``; all
   wrapped to ``(-pi, pi]``.
4. Ball SPEED is a constant (``settings.speed_ball``) -- only direction
   changes on reflection.
5. The ball then moves using the new heading, and is clipped to its own
   bounds.
6. A SECOND finite-state computation (``fs_after``), using the NEW ball
   position (and the same new paddle position), determines the actual
   terminal/fail/reward outcome -- do not conflate ``fs_before`` and
   ``fs_after``.
7. ``time_still`` resets to 0 on EITHER a paddle hit OR any paddle
   movement (``action.is_move()``), and only accumulates while BOTH idle
   and no hit.
8. ``is_fail == is_terminal`` always (episode ends ONLY on a miss, no
   separate "won"/time-based terminal condition inside the environment).
9. Reward uses the PRE-step ``state.time_still()`` (not the new state's)
   for the "waited a while before the hit" bonus -- the single most
   important reward-timing detail in this chapter
   (``reward_UsesPreStepTimeStill_OnHit``/``rewardUsesPreHitTstill`` in
   Java). ``pen_move`` applies whenever ``action.is_move()``, `pen_fail``
   whenever ``is_fail`` -- all three terms are additive and independent.
10. ``step`` must NOT mutate its input ``state`` (StatePong's update
    helpers are pure -- see ``test_state_pong.py``).

Assumed module paths: ``src/chapters/ch14/implem/pong/environment_pong.py``
(``EnvironmentPong.of(settings)``, ``.step(state, action) -> StepReturn``),
``src/chapters/ch14/domain/environment/step_return.py``
(``StepReturn(state_new, is_terminal, is_fail, reward)``),
``src/chapters/ch14/implem/pong/state_pong.py``,
``src/chapters/ch14/implem/pong/pos_xy.py``,
``src/chapters/ch14/implem/pong/action_pong.py``
(``ActionPong.LEFT/STILL/RIGHT``), ``src/chapters/ch14/factory/factory_pong_settings.py``.
"""
import math

import pytest

from src.chapters.ch14.factory.factory_pong_settings import create as create_pong_settings
from src.chapters.ch14.implem.pong.action_pong import ActionPong
from src.chapters.ch14.implem.pong.environment_pong import EnvironmentPong
from src.chapters.ch14.implem.pong.pos_xy import PosXy
from src.chapters.ch14.implem.pong.state_pong import StatePong

HEAD_SOUTH = -math.pi / 2
HEAD_NORTH = math.pi / 2
STILL_FOR_A_WHILE = 0.5
EPS = 1e-9


def _wrap(a: float) -> float:
    """Wraps an angle to ``(-pi, pi]``, matching Java's ``wrapToPi``."""
    two_pi = 2.0 * math.pi
    x = ((a + math.pi) % two_pi + two_pi) % two_pi - math.pi
    return x + two_pi if x <= -math.pi else x


@pytest.fixture
def settings():
    return create_pong_settings()


@pytest.fixture
def env(settings):
    return EnvironmentPong.of(settings)


# --- Ball-hit-paddle / miss basics (TestEnvironmentPong1) ------------------


def test_step_ball_hit_paddle_reward_is_positive(env, settings):
    state = StatePong.of(
        PosXy.of(settings.x_mid(), settings.radius_ball()),
        settings.x_mid(),
        HEAD_SOUTH,
        STILL_FOR_A_WHILE)
    sr = env.step(state, ActionPong.STILL)
    assert sr.is_terminal is False
    assert sr.is_fail is False
    assert sr.reward > 0  # been still for a while


def test_step_ball_missed_paddle_reward_is_negative(env, settings):
    state = StatePong.of(
        PosXy.of(settings.x_mid(), -settings.radius_ball()),
        settings.x_max_minus_half_paddle(),  # paddle far right
        HEAD_SOUTH,
        STILL_FOR_A_WHILE)
    sr = env.step(state, ActionPong.STILL)
    assert sr.is_terminal is True
    assert sr.is_fail is True
    assert sr.reward < 0


def test_step_paddle_moved_left(env, settings):
    state = StatePong.of(
        PosXy.of(settings.x_mid(), settings.y_max()),
        settings.x_max_minus_half_paddle(),  # paddle far right
        HEAD_SOUTH,
        STILL_FOR_A_WHILE)
    sr = env.step(state, ActionPong.LEFT)
    assert sr.is_terminal is False
    assert sr.is_fail is False
    assert sr.state_new.pos_paddle.x < settings.x_max_minus_half_paddle()


def test_clip_x_for_paddle_at_edge_is_clipped(env, settings):
    state = StatePong.of(
        PosXy.of(settings.x_mid(), settings.y_max()),
        settings.x_max(),  # paddle too far right
        HEAD_SOUTH,
        STILL_FOR_A_WHILE)
    clipped_pos = env.step(state, ActionPong.LEFT).state_new.pos_paddle
    assert clipped_pos.x == pytest.approx(settings.x_max_minus_half_paddle())


def test_new_psi_hit_vertical_at_top_wall_is_reflected(env, settings):
    state = StatePong.of(
        PosXy.of(settings.x_mid(), settings.y_max() + settings.radius_ball()),
        settings.x_max(),  # paddle far right
        HEAD_NORTH,
        STILL_FOR_A_WHILE)
    new_psi = env.step(state, ActionPong.STILL).state_new.heading_angle
    assert new_psi == pytest.approx(HEAD_SOUTH)


# --- Reflections (TestEnvironmentPong2) -------------------------------------


def test_hit_horizontal_reflects_angle_sign(env, settings):
    state = StatePong.of(
        PosXy.of(settings.x_mid(), settings.y_max() + settings.radius_ball()),
        settings.x_mid(),
        +math.pi / 2,  # heading north -> should flip sign on horizontal
        0.1)
    sr = env.step(state, ActionPong.STILL)
    assert _wrap(sr.state_new.heading_angle) == pytest.approx(-math.pi / 2, abs=EPS)
    assert sr.is_terminal is False


def test_hit_vertical_reflects_pi_minus_psi(env, settings):
    state = StatePong.of(
        PosXy.of(settings.x_max() + settings.radius_ball(), settings.y_mid()),
        settings.x_mid(),
        0.0,  # east -> should become west
        0.1)
    sr = env.step(state, ActionPong.STILL)
    assert _wrap(sr.state_new.heading_angle) == pytest.approx(math.pi, abs=EPS)
    assert sr.is_terminal is False


def test_corner_hit_flips_both_components():
    settings = create_pong_settings()
    env = EnvironmentPong.of(settings)
    state = StatePong.of(
        PosXy.of(settings.x_max() + settings.radius_ball(), settings.y_max() + settings.radius_ball()),
        settings.x_mid(),
        math.pi / 4,  # NE
        0.1)
    new_psi = env.step(state, ActionPong.STILL).state_new.heading_angle
    assert _wrap(new_psi) == pytest.approx(_wrap(math.pi / 4 + math.pi), abs=EPS)  # NE -> SW


def test_speed_magnitude_is_preserved_on_reflection(env, settings):
    state = StatePong.of(
        PosXy.of(settings.x_max() + settings.radius_ball(), settings.y_mid()),
        settings.x_mid(),
        0.3,
        0.1)
    sr = env.step(state, ActionPong.STILL)
    v = sr.state_new.vel_ball
    assert v.abs() == pytest.approx(settings.speed_ball(), abs=EPS)


# --- Paddle clipping and movement -------------------------------------------


def test_paddle_clips_at_left_edge(env, settings):
    state = StatePong.of(
        PosXy.of(settings.x_mid(), settings.y_max()),
        settings.x_min(),  # too far left
        0.0,
        0.1)
    sr = env.step(state, ActionPong.RIGHT)
    assert sr.state_new.pos_paddle.x == pytest.approx(settings.x_min_plus_half_paddle(), abs=EPS)


def test_still_action_does_not_move_paddle(env, settings):
    x0 = settings.x_mid()
    state = StatePong.of(PosXy.of(settings.x_mid(), settings.y_max()), x0, 0.0, 0.1)
    sr = env.step(state, ActionPong.STILL)
    assert sr.state_new.pos_paddle.x == pytest.approx(x0, abs=EPS)


# --- time_still / reward semantics ------------------------------------------


def test_time_still_resets_to_zero_on_move_with_no_hit(env, settings):
    t0 = 0.7
    state = StatePong.of(
        PosXy.of(settings.x_mid(), settings.y_max()),
        settings.x_mid(),
        +math.pi / 2,  # north -> no crash this step
        t0)
    sr = env.step(state, ActionPong.LEFT)
    assert sr.state_new.time_still == pytest.approx(0.0, abs=EPS)
    assert sr.is_terminal is False
    assert sr.is_fail is False


def test_time_still_accumulates_when_idle_with_no_hit(env, settings):
    t0 = 0.3
    state = StatePong.of(
        PosXy.of(settings.x_mid(), settings.y_max()),
        settings.x_mid(),
        +math.pi / 2,  # north, no crash
        t0)
    sr = env.step(state, ActionPong.STILL)
    assert sr.state_new.time_still == pytest.approx(t0 + settings.time_step(), abs=EPS)
    assert sr.is_terminal is False
    assert sr.is_fail is False


def test_time_still_resets_on_paddle_hit_with_no_move(env, settings):
    t0 = 0.5
    state = StatePong.of(
        PosXy.of(settings.x_mid(), settings.radius_ball()),
        settings.x_mid(),  # paddle centered -> hit
        -math.pi / 2,
        t0)
    sr = env.step(state, ActionPong.STILL)
    assert sr.state_new.time_still == pytest.approx(0.0, abs=EPS)
    assert sr.is_terminal is False
    assert sr.is_fail is False
    assert sr.reward > 0  # got the wait bonus


def test_time_still_resets_on_paddle_hit_with_move_reward_is_wait_bonus_minus_move_penalty(env, settings):
    t0 = 0.4
    state = StatePong.of(
        PosXy.of(settings.x_mid(), settings.radius_ball()),
        settings.x_mid(),
        -math.pi / 2,  # south -> crash
        t0)
    sr = env.step(state, ActionPong.LEFT)
    assert sr.state_new.time_still == pytest.approx(0.0, abs=EPS)
    assert sr.is_terminal is False
    assert sr.is_fail is False
    # reward = +t0 (crash bonus) - 1 (move penalty)
    assert sr.reward == pytest.approx(t0 - 1.0, abs=1e-6)


def test_reward_uses_pre_step_time_still_on_hit(env, settings):
    """The single most important reward-timing detail in this chapter's
    environment (ch14-analysis.md section 6): the wait-bonus uses the
    OLD state's time_still, not the new state's."""
    t_short, t_long = 0.2, 0.6
    s_short = StatePong.of(
        PosXy.of(settings.x_mid(), settings.radius_ball()), settings.x_mid(), -math.pi / 2, t_short)
    s_long = StatePong.of(
        PosXy.of(settings.x_mid(), settings.radius_ball()), settings.x_mid(), -math.pi / 2, t_long)

    r_short = env.step(s_short, ActionPong.STILL).reward
    r_long = env.step(s_long, ActionPong.STILL).reward

    assert r_long - r_short == pytest.approx(t_long - t_short, abs=1e-9)


def test_move_penalty_applies_identically_to_left_and_right_when_no_hit(env, settings):
    state = StatePong.of(
        PosXy.of(settings.x_mid(), settings.y_max()),
        settings.x_mid(),
        +math.pi / 2,  # north, no crash
        0.5)
    r_idle = env.step(state, ActionPong.STILL).reward
    r_left = env.step(state, ActionPong.LEFT).reward
    r_right = env.step(state, ActionPong.RIGHT).reward

    assert r_left == pytest.approx(r_idle - 1.0, abs=EPS)
    assert r_right == pytest.approx(r_idle - 1.0, abs=EPS)


def test_miss_paddle_is_terminal_and_fail_with_big_negative_reward(env, settings):
    state = StatePong.of(
        PosXy.of(settings.x_mid(), -settings.radius_ball()),
        settings.x_max_minus_half_paddle(),  # far right -> miss
        -math.pi / 2,
        0.1)
    sr = env.step(state, ActionPong.STILL)
    assert sr.is_terminal is True
    assert sr.is_fail is True
    assert sr.reward <= -100.0


def test_wall_bounce_is_not_terminal(env, settings):
    state = StatePong.of(
        PosXy.of(settings.x_mid(), settings.y_max() + settings.radius_ball()),
        settings.x_mid(),
        +math.pi / 2,
        0.1)
    sr = env.step(state, ActionPong.STILL)
    assert sr.is_terminal is False
    assert sr.is_fail is False


# --- Immutability ------------------------------------------------------------


def test_step_does_not_mutate_input_state(env, settings):
    state = StatePong.of(PosXy.of(settings.x_mid(), settings.y_max()), settings.x_mid(), 0.1, 0.2)
    ball0 = state.pos_ball
    paddle_x0 = state.pos_paddle.x
    psi0 = state.heading_angle
    t0 = state.time_still

    env.step(state, ActionPong.STILL)

    assert state.pos_ball == ball0
    assert state.pos_paddle.x == pytest.approx(paddle_x0, abs=EPS)
    assert state.heading_angle == pytest.approx(psi0, abs=EPS)
    assert state.time_still == pytest.approx(t0, abs=EPS)
