"""Which ``MeasuresCannon`` field a plot reads, with its axis description.
ANGLE/MEAN/STD convert the stored radians to degrees for plotting;
DISTANCE/GRADLOGZMEAN/GRADLOGZSTD/RETURN_MINUS_BASE/BASE read their field
directly.
"""
from __future__ import annotations

import math
from enum import Enum


def _degrees(value_rad: float) -> float:
    return math.degrees(value_rad)


class MeasuresCannonEnum(Enum):
    RETURN_MINUS_BASE = ("ReturnMinusBase", lambda m: m.return_minus_base)
    BASE = ("Base (m)", lambda m: m.base)
    ANGLE = ("Angle", lambda m: _degrees(m.angle))
    DISTANCE = ("Distance (m)", lambda m: m.distance)
    GRADLOGZMEAN = ("Grad log zm", lambda m: m.grad_log_z_mean)
    GRADLOGZSTD = ("Grad log zs", lambda m: m.grad_log_z_std)
    MEAN = ("Mean angle (Degrees)", lambda m: _degrees(m.mean))
    STD = ("Std. angle (Degrees)", lambda m: _degrees(m.std))

    def __init__(self, description: str, map_function) -> None:
        self.description = description
        self.map_function = map_function
