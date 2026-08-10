"""Tabular dict-backed state -> value memory for a grid environment.

``fit`` returns the pre-update TD error (``value_tar - val_old``),
computed before the memory is written.
"""
from __future__ import annotations

from src.core.gridrl.state_grid import StateGrid


class StateValueMemoryGrid:
    def __init__(self, default_state_value: float, map_value: dict[StateGrid, float] | None = None) -> None:
        self.default_state_value = default_state_value
        self._map_value: dict[StateGrid, float] = {} if map_value is None else map_value

    @staticmethod
    def create_zero_default() -> "StateValueMemoryGrid":
        return StateValueMemoryGrid(0.0)

    @staticmethod
    def of(default_state_value: float) -> "StateValueMemoryGrid":
        return StateValueMemoryGrid(default_state_value)

    def size(self) -> int:
        return len(self._map_value)

    def is_empty(self) -> bool:
        return len(self._map_value) == 0

    def key_set(self):
        return self._map_value.keys()

    def read(self, s: StateGrid) -> float:
        return self._map_value.get(s, self.default_state_value)

    def fit(self, s: StateGrid, value_tar: float, learning_rate: float) -> float:
        val_old = self.read(s)
        err = value_tar - val_old
        self.write(s, val_old + learning_rate * err)
        return err

    def write(self, s: StateGrid, value: float) -> None:
        self._map_value[s] = value

    def __repr__(self) -> str:
        lines = [f"{state}: {value}" for state, value in self._map_value.items()]
        return "MemoryGrid{" + "\n".join(lines) + "}"
