"""Parameters of the parking environment: capacity, fee levels,
arrival/departure probabilities, and the step budget.

``prob_charging_request`` is kept for structural fidelity with the Java
record but is never read by any behavioral code in this chapter (dead
data, confirmed by ch8-analysis.md) -- every arrival redraws its fee via
an unconditional ``FeeEnum.random()``, with no probability gate at all.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.chapters.ch8.domain.environment.state_parking import StateParking


@dataclass(frozen=True)
class ParkingParameters:
    n_spots: int
    fee_charging: float
    fee_no_charging: float
    prob_arriving: float
    prob_departing: float
    prob_charging_request: float
    max_steps: int

    def is_arriving(self) -> bool:
        return random.random() < self.prob_arriving

    def is_departing(self) -> bool:
        return random.random() < self.prob_departing

    def is_max_steps_exceeded(self, state: "StateParking") -> bool:
        return state.n_steps >= self.max_steps

    def n_occup_as_int(self, n_occup: float) -> int:
        return math.ceil(n_occup)
