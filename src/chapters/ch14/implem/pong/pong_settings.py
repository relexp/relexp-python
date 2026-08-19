"""The fixed physics configuration for one Pong game (arena size, ball
radius, paddle length, speeds, timestep, rewards).

Deliberately NOT a plain-attribute dataclass like this chapter's other
value objects: it is used throughout the ported test suite via zero-arg
accessor METHODS (``settings.x_max()``, not ``settings.x_max``), mirroring
Java's record-accessor style -- this is the one place in the chapter where
that convention is preserved literally, since the test contract already
committed to it.

``speed_paddle_max`` is dropped (Java's field is declared but never read
anywhere in the shipped chapter -- see ch14-conversion-notes.md).
"""
from __future__ import annotations

import math
from typing import ClassVar, List


class PongSettings:
    X_MIN: ClassVar[float] = 0.0
    Y_MIN: ClassVar[float] = 0.0

    def __init__(
            self,
            x_max: float,
            y_max: float,
            radius_ball: float,
            length_paddle: float,
            speed_ball: float,
            min_heading_angle_rad: float,
            time_step: float,
            pen_move: float,
            pen_fail: float,
            max_time: float,
    ):
        self._x_max = x_max
        self._y_max = y_max
        self._radius_ball = radius_ball
        self._length_paddle = length_paddle
        self._speed_ball = speed_ball
        self._min_heading_angle_rad = min_heading_angle_rad
        self._time_step = time_step
        self._pen_move = pen_move
        self._pen_fail = pen_fail
        self._max_time = max_time

    # --- plain accessors ---------------------------------------------------

    def x_max(self) -> float:
        return self._x_max

    def y_max(self) -> float:
        return self._y_max

    def radius_ball(self) -> float:
        return self._radius_ball

    def length_paddle(self) -> float:
        return self._length_paddle

    def speed_ball(self) -> float:
        return self._speed_ball

    def min_heading_angle_rad(self) -> float:
        return self._min_heading_angle_rad

    def time_step(self) -> float:
        return self._time_step

    def pen_move(self) -> float:
        return self._pen_move

    def pen_fail(self) -> float:
        return self._pen_fail

    def max_time(self) -> float:
        return self._max_time

    # --- derived accessors ---------------------------------------------------

    def x_min(self) -> float:
        return PongSettings.X_MIN

    def y_min(self) -> float:
        return PongSettings.Y_MIN

    def x_mid(self) -> float:
        return self._x_max / 2

    def y_mid(self) -> float:
        return self._y_max / 2

    def half_paddle_length(self) -> float:
        return self._length_paddle / 2

    def half_radius_ball(self) -> float:
        return self._radius_ball / 2

    def x_min_plus_half_paddle(self) -> float:
        return self.x_min() + self.half_paddle_length()

    def x_max_minus_half_paddle(self) -> float:
        return self._x_max - self.half_paddle_length()

    def x_min_plus_half_radius_ball(self) -> float:
        return self.x_min() + self.half_radius_ball()

    def x_max_minus_half_radius_ball(self) -> float:
        return self._x_max - self.half_radius_ball()

    def y_min_plus_half_radius_ball(self) -> float:
        return self.y_min() + self.half_radius_ball()

    def y_max_minus_half_radius_ball(self) -> float:
        return self._y_max - self.half_radius_ball()

    def max_heading_angle_rad(self) -> float:
        return math.pi - self._min_heading_angle_rad

    def time_max_hit_bottom(self) -> float:
        if not self._speed_ball > 0:
            raise ValueError("speed_ball must be > 0")
        if not self._min_heading_angle_rad > 0:
            raise ValueError("min_heading_angle_rad must be > 0")
        vy_min = self._speed_ball * math.sin(self._min_heading_angle_rad)
        return self._y_max / vy_min

    def time_min_hit_bottom(self) -> float:
        return 0.0

    def time_max_hit_space(self, nk: int) -> List[float]:
        return _linspace(0.0, self.time_max_hit_bottom(), nk)

    def delta_x_space(self, nk: int) -> List[float]:
        return _linspace(0.0, self._x_max, nk)


def _linspace(start: float, end: float, n: int) -> List[float]:
    if n <= 1:
        return [start]
    step = (end - start) / (n - 1)
    return [start + step * i for i in range(n)]
