"""Which ``MeasuresBanditNeural`` field a plot reads, with its axis
description.
"""
from __future__ import annotations

from enum import Enum


class MeasuresBanditNeuralEnum(Enum):
    LOSS = ("Loss", lambda m: m.loss)
    VALUE_LEFT = ("Action value left", lambda m: m.value_left)
    VALUE_RIGHT = ("Action value right", lambda m: m.value_right)

    def __init__(self, description: str, map_function) -> None:
        self.description = description
        self.map_function = map_function
