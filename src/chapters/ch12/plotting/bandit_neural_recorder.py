"""Accumulates one ``MeasuresBanditNeural`` snapshot per training epoch
and maps the recorded history into per-measure trajectories for plotting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch12.plotting.measures_bandit_neural import MeasuresBanditNeural
from src.chapters.ch12.plotting.measures_bandit_neural_enum import MeasuresBanditNeuralEnum


@dataclass
class BanditNeuralRecorder:
    measures: list[MeasuresBanditNeural] = field(default_factory=list)

    @staticmethod
    def empty() -> "BanditNeuralRecorder":
        return BanditNeuralRecorder()

    def add(self, measures: MeasuresBanditNeural) -> None:
        self.measures.append(measures)

    def is_empty(self) -> bool:
        return len(self.measures) == 0

    def trajectory(self, measure: MeasuresBanditNeuralEnum) -> list[float]:
        return [measure.map_function(m) for m in self.measures]

    def size(self) -> int:
        return len(self.measures)
