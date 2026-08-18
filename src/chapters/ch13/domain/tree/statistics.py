"""Running (learning-rate-weighted) mean of the returns backed up to a
single tree node: ``count`` visits and ``value`` the incremental mean.
With ``learning_rate=1.0`` this is the plain arithmetic mean of every
return ever backed up; a lower learning rate (used for the "defensive"
backup regime) down-weights later returns relative to a plain running mean.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Statistics:
    count: int = 0
    value: float = 0.0

    @staticmethod
    def initial() -> "Statistics":
        return Statistics(0, 0.0)

    def update(self, learning_rate: float, single_return: float) -> None:
        self.count += 1
        self.value = self.value + learning_rate / self.count * (single_return - self.value)
