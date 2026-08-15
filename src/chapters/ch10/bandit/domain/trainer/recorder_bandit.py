"""Accumulates one ``MeasuresBandit`` snapshot per training step and maps
the recorded history into per-measure trajectories for plotting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch10.plotting.measures_bandit import MeasuresBandit
from src.chapters.ch10.plotting.measures_bandit_enum import MeasuresBanditEnum


@dataclass
class RecorderBandit:
    measures: list[MeasuresBandit] = field(default_factory=list)

    @staticmethod
    def empty() -> "RecorderBandit":
        return RecorderBandit()

    def add(self, measures_bandit: MeasuresBandit) -> None:
        self.measures.append(measures_bandit)

    def is_empty(self) -> bool:
        return len(self.measures) == 0

    def trajectory(self, measure: MeasuresBanditEnum) -> list[float]:
        return [measure.map_function(m) for m in self.measures]

    def size(self) -> int:
        return len(self.measures)

    def clear(self) -> None:
        self.measures.clear()
