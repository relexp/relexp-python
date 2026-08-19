"""The one fixed Pong physics configuration used everywhere in this
chapter -- tests and running alike, no test/running split for the
environment itself.
"""
from __future__ import annotations

import math

from src.chapters.ch14.implem.pong.pong_settings import PongSettings


def create() -> PongSettings:
    return PongSettings(
        x_max=1.0,
        y_max=1.0,
        radius_ball=0.01,
        length_paddle=0.2,
        speed_ball=1.0,
        min_heading_angle_rad=math.pi / 4,  # 45 degrees
        time_step=0.1,
        pen_move=-1.0,
        pen_fail=-100.0,
        max_time=100.0,
    )
