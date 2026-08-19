"""A plain 2D velocity vector, used only for the ball -- constructed from a
speed magnitude and a heading angle, never from raw (x, y) components
directly (except ``zero()``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class VelocityXy:
    x: float
    y: float

    @staticmethod
    def of(speed: float, heading_angle: float) -> "VelocityXy":
        return VelocityXy(speed * math.cos(heading_angle), speed * math.sin(heading_angle))

    @staticmethod
    def zero() -> "VelocityXy":
        return VelocityXy(0.0, 0.0)

    def abs(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y)
