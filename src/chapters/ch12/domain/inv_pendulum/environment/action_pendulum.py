"""The inverted pendulum's discrete torque action space.

``get_all_actions()``'s order (CCW, N, CW) is load-bearing: it is how the
3-output Q-value network's columns map to actions everywhere in this
chapter (agent memory fitting, target calculation, plotting).
"""
from __future__ import annotations

import random
from enum import Enum


class ActionPendulum(Enum):
    CCW = (-2.0, "<-")
    N = (0.0, "0")
    CW = (2.0, "->")

    def __init__(self, torque: float, arrow: str) -> None:
        self.torque = torque
        self.arrow = arrow

    @staticmethod
    def get_all_actions() -> list["ActionPendulum"]:
        return [ActionPendulum.CCW, ActionPendulum.N, ActionPendulum.CW]

    @staticmethod
    def random() -> "ActionPendulum":
        return random.choice(ActionPendulum.get_all_actions())

    def __str__(self) -> str:
        return self.arrow
