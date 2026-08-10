"""Dict-backed state-value memory for the splitting-path MC evaluation;
an unwritten read returns ``DEFAULT_VALUE``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch5.implem.splitting.state_splitting_mc import StateSplittingMc

DEFAULT_VALUE = 0.0


@dataclass
class StateMemorySplitting:
    _state_value_map: dict[StateSplittingMc, float] = field(default_factory=dict)

    @staticmethod
    def create() -> "StateMemorySplitting":
        return StateMemorySplitting()

    def read(self, state: StateSplittingMc) -> float:
        return self._state_value_map.get(state, DEFAULT_VALUE)

    def write(self, state: StateSplittingMc, value: float) -> None:
        self._state_value_map[state] = value

    def is_empty(self) -> bool:
        return len(self._state_value_map) == 0

    def is_present(self, state: StateSplittingMc) -> bool:
        return state in self._state_value_map

    def size(self) -> int:
        return len(self._state_value_map)
