"""The result of one cannon environment step: reward, resulting distance
(meters), and the fired angle (radians) echoed back unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StepReturnCannon:
    reward: float
    distance: float
    angle: float
