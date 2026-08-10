"""Dict-backed per-position state-value memory for the random-walk MC
evaluation; an unwritten read returns ``DEFAULT_VALUE``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch5.implem.walk.state_walk import StateWalk

DEFAULT_VALUE = 0.0


@dataclass
class MemoryWalk:
    _state_value_map: dict[StateWalk, float] = field(default_factory=dict)

    @staticmethod
    def create() -> "MemoryWalk":
        return MemoryWalk()

    def read(self, state: StateWalk) -> float:
        return self._state_value_map.get(state, DEFAULT_VALUE)

    def write(self, state: StateWalk, value: float) -> None:
        self._state_value_map[state] = value

    def is_empty(self) -> bool:
        return len(self._state_value_map) == 0

    def is_present(self, state: StateWalk) -> bool:
        return state in self._state_value_map

    def size(self) -> int:
        return len(self._state_value_map)
