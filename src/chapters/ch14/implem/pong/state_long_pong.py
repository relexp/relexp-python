"""The reduced state used only by the long memory: time until the ball
reaches the floor, and the (direction-agnostic) distance between the ball
and paddle at that moment. Decoupled from the full ``StatePong`` the
environment and rollouts use.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StateLongPong:
    time_hit: float
    delta_x: float

    @staticmethod
    def of(time_hit: float, delta_x: float) -> "StateLongPong":
        return StateLongPong(time_hit, delta_x)
