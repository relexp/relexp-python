"""Which ``MeasuresOneDimRegressionNeural`` field a plot reads, with its
axis description: LOSS (the MSE loss), PRED1 (prediction at x=1), PRED10
(prediction at x=10).
"""
from __future__ import annotations

from enum import Enum


class MeasuresOneDimRegressionNeuralEnum(Enum):
    LOSS = ("Loss", lambda m: m.error)
    PRED1 = ("Prediction at x=1", lambda m: m.value_left)
    PRED10 = ("Prediction at x=10", lambda m: m.value_right)

    def __init__(self, description: str, map_function) -> None:
        self.description = description
        self.map_function = map_function
