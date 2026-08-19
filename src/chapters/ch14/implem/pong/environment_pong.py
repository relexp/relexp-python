"""The Pong physics step. Exact order matters and is preserved from Java:

1. The paddle moves and is clipped FIRST.
2. The wall/paddle-hit check that decides ball reflection (``fs_before``)
   uses the OLD (pre-step) ball position together with the NEW
   (already-moved) paddle position.
3. The ball's new heading is derived from ``fs_before`` and wrapped to
   ``(-pi, pi]``; ball SPEED is constant, only direction changes.
4. The ball then moves using the new heading and is clipped to its bounds.
5. A SECOND finite-state computation (``fs_after``), using the NEW ball
   position, determines the actual terminal/fail/reward outcome.
6. ``time_still`` resets to 0 on either a paddle hit or any paddle
   movement, and only accumulates while both idle and no hit.
7. The reward's "waited a while before the hit" bonus uses the PRE-step
   ``state.time_still`` -- not the new state's.

Episodes end ONLY on a missed paddle (``is_fail == is_terminal`` always);
there is no separate "won" or time-based terminal condition here.
"""
from __future__ import annotations

import math

from src.chapters.ch14.domain.environment.step_return import StepReturn
from src.chapters.ch14.implem.pong.action_pong import ActionPong
from src.chapters.ch14.implem.pong.finite_state import FiniteState
from src.chapters.ch14.implem.pong.pong_settings import PongSettings
from src.chapters.ch14.implem.pong.pos_xy import PosXy
from src.chapters.ch14.implem.pong.state_pong import StatePong
from src.chapters.ch14.implem.pong.velocity_xy import VelocityXy
from src.core.util.math_util import clip


class EnvironmentPong:
    def __init__(self, settings: PongSettings):
        self.settings = settings

    @staticmethod
    def of(settings: PongSettings) -> "EnvironmentPong":
        return EnvironmentPong(settings)

    def step(self, state: StatePong, action: ActionPong) -> StepReturn:
        s = self.settings
        new_pos_paddle0 = state.new_x_pos_paddle(action, s.time_step())
        new_pos_paddle = self._clip_x_for_paddle(new_pos_paddle0)
        fs_before = FiniteState.of(state.pos_ball, new_pos_paddle, s)
        new_psi = self._new_psi(state.heading_angle, fs_before)
        new_vel_ball = VelocityXy.of(s.speed_ball(), new_psi)
        new_pos_ball = state.new_pos_ball(new_vel_ball, s.time_step())
        new_pos_ball = self._clip_x_and_y_for_ball(new_pos_ball)
        fs_after = FiniteState.of(new_pos_ball, new_pos_paddle, s)
        new_time_still = self._calculate_new_time_still(state, action, fs_after)
        new_state = StatePong(
            pos_ball=new_pos_ball,
            vel_ball=new_vel_ball,
            pos_paddle=new_pos_paddle,
            heading_angle=new_psi,
            time_still=new_time_still,
            finite_state=fs_after,
        )
        is_fail = fs_after.is_ball_lost
        reward = self._calculate_reward(state, action, fs_after, is_fail)

        return StepReturn(state_new=new_state, is_terminal=is_fail, is_fail=is_fail, reward=reward)

    def _clip_x_for_paddle(self, pos: PosXy) -> PosXy:
        s = self.settings
        return PosXy.of(clip(pos.x, s.half_paddle_length(), s.x_max_minus_half_paddle()), pos.y)

    def _clip_x_and_y_for_ball(self, pos: PosXy) -> PosXy:
        s = self.settings
        return PosXy.of(
            clip(pos.x, s.x_min_plus_half_radius_ball(), s.x_max_minus_half_radius_ball()),
            clip(pos.y, s.y_min_plus_half_radius_ball(), s.y_max_minus_half_radius_ball()),
        )

    @staticmethod
    def _new_psi(psi: float, finite_state: FiniteState) -> float:
        hit_v = finite_state.is_hit_vert  # side wall
        hit_h = finite_state.is_hit_hor  # floor/ceiling

        if hit_v and hit_h:
            return _wrap_to_pi(psi + math.pi)  # corner: flip both components
        if hit_v:
            return _wrap_to_pi(math.pi - psi)  # vertical reflection
        if hit_h:
            return _wrap_to_pi(-psi)  # horizontal reflection
        return _wrap_to_pi(psi)

    def _calculate_new_time_still(self, state: StatePong, action: ActionPong, finite_state: FiniteState) -> float:
        return 0.0 if (finite_state.is_ball_hit_paddle or action.is_move()) else state.time_still + self.settings.time_step()

    def _calculate_reward(self, state: StatePong, action: ActionPong, finite_state: FiniteState, is_fail: bool) -> float:
        s = self.settings
        reward = 0.0
        if finite_state.is_ball_hit_paddle:
            reward += state.time_still
        if action.is_move():
            reward += s.pen_move()
        if is_fail:
            reward += s.pen_fail()
        return reward


def _wrap_to_pi(a: float) -> float:
    two_pi = 2.0 * math.pi
    x = ((a + math.pi) % two_pi + two_pi) % two_pi - math.pi
    return x + two_pi if x <= -math.pi else x
