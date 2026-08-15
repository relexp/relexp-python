"""Accumulates one ``MeasuresOneDimRegressionNeural`` snapshot per
training iteration and maps the recorded history into per-measure
trajectories for plotting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch9.plotting.measures_one_dim_regression_neural import (
    MeasuresOneDimRegressionNeural,
)
from src.chapters.ch9.plotting.measures_one_dim_regression_neural_enum import (
    MeasuresOneDimRegressionNeuralEnum,
)


@dataclass
class NeuralOneDimRegressionRecorder:
    measures_list: list[MeasuresOneDimRegressionNeural] = field(default_factory=list)

    @staticmethod
    def empty() -> "NeuralOneDimRegressionRecorder":
        return NeuralOneDimRegressionRecorder()

    def add(self, measures: MeasuresOneDimRegressionNeural) -> None:
        self.measures_list.append(measures)

    def trajectory(self, measure: MeasuresOneDimRegressionNeuralEnum) -> list[float]:
        return [measure.map_function(m) for m in self.measures_list]
