"""Which ``MeasuresPendulumSimulation`` field/derived-value a plot reads,
with its axis description.
"""
from __future__ import annotations

from enum import Enum


class MeasuresPendulumSimulationEnum(Enum):
    TIME = ("Time", lambda m: m.time)
    TIME_MS = ("Time", lambda m: m.time_in_millis())
    ANGLE = ("Angle", lambda m: m.angle)
    ANGLE_DEG = ("Angle", lambda m: m.angle_in_degrees())
    ANGLE_MAX = ("Angle", lambda m: m.max_angle)
    ANGLE_MAX_DEG = ("Angle", lambda m: m.max_angle_deg())
    ANGULAR_SPEED = ("Angular speed", lambda m: m.angular_speed)
    ANGULAR_SPEED_DEG = ("Angular speed", lambda m: m.angular_speed_in_deg_per_sec())
    TORQUE = ("Torque", lambda m: m.torque)
    TORQUE_X10 = ("Torque", lambda m: m.torque_x10())

    def __init__(self, description: str, map_function) -> None:
        self.description = description
        self.map_function = map_function
