"""Builds Pong start states: a genuinely random one (used as the
production ``stateSupplier``), plus several fixed named states used by
tests. Note the random start paddle x is NOT clipped to the paddle's own
half-length bounds here (unlike the ball) -- it is only clipped on the
first ``step()`` call inside ``EnvironmentPong``.
"""
from __future__ import annotations

import math
import random

from src.chapters.ch14.implem.pong.pong_settings import PongSettings
from src.chapters.ch14.implem.pong.pos_xy import PosXy
from src.chapters.ch14.implem.pong.state_pong import StatePong

T_STILL = 0.0


class FactoryStatePong:
    def __init__(self, pong_settings: PongSettings):
        self.pong_settings = pong_settings

    @staticmethod
    def of(pong_settings: PongSettings) -> "FactoryStatePong":
        return FactoryStatePong(pong_settings)

    def random(self) -> StatePong:
        s = self.pong_settings
        is_head_north = random.random() > 0.5
        heading_angle = random.uniform(s.min_heading_angle_rad(), s.max_heading_angle_rad())
        x_ball = random.uniform(s.radius_ball(), s.x_max_minus_half_radius_ball())
        y_ball = random.uniform(s.radius_ball(), s.y_max_minus_half_radius_ball())
        x_paddle = random.uniform(0.0, s.x_max())
        return StatePong.of(
            PosXy.of(x_ball, y_ball),
            x_paddle,
            heading_angle if is_head_north else -heading_angle,
            T_STILL,
        )

    def will_fail(self) -> StatePong:
        s = self.pong_settings
        return StatePong.of(PosXy.of(s.radius_ball(), s.y_mid()), s.x_max_minus_half_paddle(), -math.pi / 2, T_STILL)

    def mid_mid_south(self) -> StatePong:
        s = self.pong_settings
        return StatePong.of(PosXy.of(s.x_mid(), s.y_mid()), s.x_mid(), -math.pi / 2, T_STILL)

    def mid_mid_north(self) -> StatePong:
        s = self.pong_settings
        return StatePong.of(PosXy.of(s.x_mid(), s.y_mid()), s.x_mid(), math.pi / 2, T_STILL)

    def doomed(self) -> StatePong:
        s = self.pong_settings
        return StatePong.of(
            PosXy.of(s.x_max_minus_half_radius_ball(), s.y_mid() / 2), s.x_min_plus_half_paddle(), -math.pi / 2, T_STILL)

    def state_ball_x_max_paddle_mid_head_south(self, y: float) -> StatePong:
        s = self.pong_settings
        return StatePong.of(PosXy.of(s.x_max_minus_half_radius_ball(), y), s.x_mid(), -math.pi / 2, T_STILL)
