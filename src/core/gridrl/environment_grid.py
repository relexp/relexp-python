"""Structural interface for a grid environment."""
from __future__ import annotations

from typing import Protocol

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.informer_grid_params import InformerGridParamsI
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.step_return_grid import StepReturnGrid


class EnvironmentGridI(Protocol):
    def name(self) -> str:
        ...

    def step(self, state: StateGrid, action: ActionGrid) -> StepReturnGrid:
        ...

    def informer(self) -> InformerGridParamsI:
        ...
