"""The 3 paddle actions: move left/right at a fixed speed multiplier, or
stay still.
"""
from __future__ import annotations

from enum import Enum


class ActionPong(Enum):
    LEFT = -1.0
    STILL = 0.0
    RIGHT = 1.0

    def vel_paddle_x(self) -> float:
        return self.value

    def is_still(self) -> bool:
        return self is ActionPong.STILL

    def is_move(self) -> bool:
        return not self.is_still()
