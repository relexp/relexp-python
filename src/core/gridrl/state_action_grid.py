"""A (state, action) pair, used as a hashable memory key.

Java reference: core.gridrl.StateActionGrid
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\gridrl\\StateActionGrid.java)

Java is a plain ``record(state, action)`` with an ``of(state, action)``
factory; records get value-based ``equals``/``hashCode`` for free, which
is exactly what ``StateActionMemoryGrid`` relies on to use it as a
``Map<StateActionGrid, Double>`` key. Translated as a frozen (hashable)
dataclass, mirroring ``StateGrid``'s existing translation pattern
(src/core/gridrl/state_grid.py). Java's int-based ``of(x, y, action)``
overload is not translated -- unused by chapter 4.
"""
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
