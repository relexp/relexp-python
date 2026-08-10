"""Structural interface for a one-step TD grid-world trainer."""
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
