"""Accumulates one ``MeasuresPendulumSimulation`` snapshot per recorded
step of a simulation/evaluation run.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch12.plotting.measures_pendulum_simulation import MeasuresPendulumSimulation
from src.chapters.ch12.plotting.measures_pendulum_simulation_enum import MeasuresPendulumSimulationEnum


@dataclass
class RecorderPendulumMeasure:
    measures: list[MeasuresPendulumSimulation] = field(default_factory=list)

    @staticmethod
    def empty() -> "RecorderPendulumMeasure":
        return RecorderPendulumMeasure()

    def add(self, measures: MeasuresPendulumSimulation) -> None:
        self.measures.append(measures)

    def is_empty(self) -> bool:
        return len(self.measures) == 0

    def trajectory(self, measure: MeasuresPendulumSimulationEnum) -> list[float]:
        return [measure.map_function(m) for m in self.measures]
