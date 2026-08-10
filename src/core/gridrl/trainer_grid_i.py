"""Structural interface for a one-step TD grid-world trainer.

Java reference: core.gridrl.TrainerGridI
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\TrainerGridI.java)

Java's ``train(AnimationGridI animation)`` threads an animation hook
through the episode loop even in the non-animated path (via a no-op
``AnimationDummy``). Per CLAUDE.md ("Animations are not required") and
ch4-analysis.md sections 2/9/10, the Python translation drops the
parameter entirely -- ``train()`` takes no arguments.
"""
from __future__ import annotations

from typing import Protocol

from src.core.gridrl.trainer_grid_dependencies import TrainerGridDependencies
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import (
    RecorderProgressMeasures,
)


class TrainerGridI(Protocol):
    def get_recorder(self) -> RecorderProgressMeasures:
        ...

    def get_dependencies(self) -> TrainerGridDependencies:
        ...

    def train(self) -> None:
        ...
