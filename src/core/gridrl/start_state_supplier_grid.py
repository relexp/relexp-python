"""Structural interface for supplying an episode/fit start state."""
from __future__ import annotations

from typing import Protocol

from src.core.gridrl.state_grid import StateGrid


class StartStateSupplierGridI(Protocol):
    def environment_name(self) -> str:
        ...

    def get_start_state(self) -> StateGrid:
        ...
