"""Accumulates one ``MeasuresParkingTraining`` snapshot per training step
and maps the recorded history into per-measure trajectories for plotting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch8.plotting.measures_parking_training import MeasuresParkingTraining
from src.chapters.ch8.plotting.measures_parking_training_enum import MeasuresParkingTrainingEnum


@dataclass
class RecorderTrainerParking:
    measures_list: list[MeasuresParkingTraining] = field(default_factory=list)

    @staticmethod
    def empty() -> "RecorderTrainerParking":
        return RecorderTrainerParking()

    def add(self, measures: MeasuresParkingTraining) -> None:
        self.measures_list.append(measures)

    def is_empty(self) -> bool:
        return len(self.measures_list) == 0

    def trajectory(self, measure: MeasuresParkingTrainingEnum) -> list[float]:
        return [measure.map_function(m) for m in self.measures_list]
