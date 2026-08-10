"""Enum identifying which ``ProgressMeasures`` field a trajectory extracts.

Java reference: core.plotting_rl.progress_plotting.ProgressMeasureEnum
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\plotting_rl\\progress_plotting\\ProgressMeasureEnum.java)

Each member carries a human-readable ``description`` used as the plotted
measure's axis/legend label; Java's ``toString()`` override returns the
description rather than the member name, translated here as ``__str__``.
Only ``RETURN`` and ``TD_ERROR`` are actually plotted by chapter 4
(``GridPlotShowAndSave``), but the full enum is small and cheap to
translate for forward compatibility with later chapters.

Note: ``TD_ERROR`` and ``TD_BEST_ACTION`` share the same Java description
string ("TD error") -- this must NOT be used as the Python Enum *value*
(members with equal values become aliases of each other in Python,
collapsing two genuinely distinct measures into one). The member name is
used as the value instead; ``description`` is stored as a separate
per-member attribute via ``__init__``.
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
