"""The two fee levels a parking customer can be charged. Ordinals (0/1)
match Java's declaration order (``NotCharging`` before ``Charging``) and
are relied on by ``AgentMemoryFactory``'s deterministic mock-value fixture.
"""
from __future__ import annotations

import random
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.chapters.ch8.domain.environment.parking_parameters import ParkingParameters


class FeeEnum(Enum):
    NotCharging = 0
    Charging = 1

    def fee_value(self, parameters: "ParkingParameters") -> float:
        return parameters.fee_charging if self is FeeEnum.Charging else parameters.fee_no_charging

    @staticmethod
    def all_fees() -> list["FeeEnum"]:
        return [FeeEnum.NotCharging, FeeEnum.Charging]

    @staticmethod
    def n_of_fees() -> int:
        return len(FeeEnum.all_fees())

    @staticmethod
    def random() -> "FeeEnum":
        return random.choice(FeeEnum.all_fees())
