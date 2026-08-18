"""A lane-change car state: position (x, y), heading angle and its time
derivative, and elapsed time. Full-field equality/hash (Java's ``equals``
deliberately skips ``time``/``headingAngleDot``, but no chapter behavior
depends on that partial equality, so it is not replicated here).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StateLane:
    x: float
    y: float
    heading_angle_dot: float
    heading_angle: float
    time: float = 0.0

    @staticmethod
    def of(x: float, y: float, heading_angle_dot: float, heading_angle: float) -> "StateLane":
        return StateLane.of_with_time(x, y, heading_angle_dot, heading_angle, 0.0)

    @staticmethod
    def of_with_time(x: float, y: float, heading_angle_dot: float, heading_angle: float,
                      time: float) -> "StateLane":
        return StateLane(x, y, heading_angle_dot, heading_angle, time)

    def copy(self) -> "StateLane":
        return StateLane.of_with_time(self.x, self.y, self.heading_angle_dot, self.heading_angle, self.time)
