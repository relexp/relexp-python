"""Result of ``BallHitFloorCalculator.calculate``: the simulated time
until the ball reaches the floor, and the ball's x-position at that
moment (independent of wherever the paddle actually is).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BallHitFloorResult:
    time_hit: float
    x_ball: float
