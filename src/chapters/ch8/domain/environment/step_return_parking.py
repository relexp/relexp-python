"""Result of one ``EnvironmentParking.step()`` call: the new state, whether
the arriving customer parked, whether a car departed, whether the
PRE-transition state had already reached ``max_steps`` (terminal), and
the reward.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch8.domain.environment.state_parking import StateParking


@dataclass(frozen=True)
class StepReturnParking:
    state_new: StateParking | None
    is_park: bool
    is_departing: bool
    is_terminal: bool
    reward: float

    @staticmethod
    def empty() -> "StepReturnParking":
        return StepReturnParking(state_new=None, is_park=False, is_departing=False, is_terminal=False, reward=0.0)
