"""The "health" of a ball/paddle position pair: geometric booleans (ball
parallel to the paddle, touching a vertical/horizontal wall, hit or missed
the paddle) recomputed on every environment step.

``is_hit_vert``/``is_ball_bottom`` use HALF the ball radius as the touch
margin (``settings.half_radius_ball()``), not the full radius -- preserved
exactly from Java, not a typo.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch14.implem.pong.pong_settings import PongSettings
from src.chapters.ch14.implem.pong.pos_xy import PosXy


@dataclass(frozen=True)
class FiniteState:
    is_ball_parallel_paddle: bool
    is_hit_vert: bool
    is_hit_hor: bool
    is_ball_hit_paddle: bool
    is_ball_lost: bool
    is_ball_bottom: bool

    @staticmethod
    def empty() -> "FiniteState":
        return FiniteState(False, False, False, False, False, False)

    @staticmethod
    def of(pos_ball: PosXy, pos_paddle: PosXy, settings: PongSettings) -> "FiniteState":
        delta_x = pos_ball.x - pos_paddle.x
        is_ball_parallel_paddle = abs(delta_x) < settings.length_paddle() / 2
        is_hit_vert = (
                pos_ball.x_below_or_equal(settings.x_min_plus_half_radius_ball())
                or pos_ball.x_above_or_equal(settings.x_max_minus_half_radius_ball())
        )
        is_ball_bottom = pos_ball.y_below_or_equal(settings.half_radius_ball())
        is_ball_hit_paddle = is_ball_bottom and is_ball_parallel_paddle
        is_hit_hor = is_ball_hit_paddle or pos_ball.y_above_or_equal(settings.y_max_minus_half_radius_ball())
        is_ball_lost = is_ball_bottom and not is_ball_parallel_paddle

        return FiniteState(
            is_ball_parallel_paddle=is_ball_parallel_paddle,
            is_hit_vert=is_hit_vert,
            is_hit_hor=is_hit_hor,
            is_ball_hit_paddle=is_ball_hit_paddle,
            is_ball_lost=is_ball_lost,
            is_ball_bottom=is_ball_bottom,
        )
