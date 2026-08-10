"""A (state, action) pair, used as a hashable memory key."""
from __future__ import annotations

from dataclasses import dataclass

from src.core.gridrl.action_grid import ActionGrid
from src.core.gridrl.state_grid import StateGrid


@dataclass(frozen=True)
class StateActionGrid:
    state: StateGrid
    action: ActionGrid

    @staticmethod
    def of(state: StateGrid, action: ActionGrid) -> "StateActionGrid":
        return StateActionGrid(state, action)
