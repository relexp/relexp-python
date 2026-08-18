"""The three lane-change steering actions, each carrying a fixed steering
angle in radians: swerve left (``NEG``), go straight (``ZERO``), swerve
right (``POS``).
"""
from __future__ import annotations

from enum import Enum


class ActionLane(Enum):
    NEG = -0.035
    ZERO = 0.0
    POS = 0.035

    @property
    def steering_angle(self) -> float:
        return self.value

    @staticmethod
    def actions() -> list["ActionLane"]:
        return list(ActionLane)
