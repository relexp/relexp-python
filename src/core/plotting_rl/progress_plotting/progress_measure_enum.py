"""Enum identifying which ``ProgressMeasures`` field a trajectory extracts.

Each member carries a human-readable ``description`` (axis/legend label,
returned by ``__str__``), stored separately since two members share one.
"""
from __future__ import annotations

from enum import Enum


class ProgressMeasureEnum(Enum):
    RETURN = ("RETURN", "Return")
    N_STEPS = ("N_STEPS", "Number of steps")
    TD_ERROR = ("TD_ERROR", "TD error")
    TD_ERROR_CLIPPED = ("TD_ERROR_CLIPPED", "TD error clipped")
    GRADIENT_ACTOR_MEAN = ("GRADIENT_ACTOR_MEAN", "Gradient actor mean")
    GRADIENT_ACTOR_MEAN_CLIPPED = ("GRADIENT_ACTOR_MEAN_CLIPPED", "Gradient actor mean clipped")
    STD_ACTOR = ("STD_ACTOR", "Standard dev. actor")
    TD_BEST_ACTION = ("TD_BEST_ACTION", "TD error")
    SIZE_MEMORY = ("SIZE_MEMORY", "Memory size")

    def __init__(self, _key: str, description: str) -> None:
        self.description = description

    def __str__(self) -> str:
        return self.description
