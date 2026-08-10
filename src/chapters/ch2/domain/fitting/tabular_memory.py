"""Discrete/tabular memory: bucket index -> value, with a default fallback.

Used by the delta-rule fitters to hold fitted values, one per bucket.
"""
from __future__ import annotations

from src.chapters.ch2.domain.fitting.fitting_parameters import FittingParameters


class TabularMemory:
    def __init__(self, parameters: FittingParameters, memory: dict[int, float]) -> None:
        self._parameters = parameters
        self._memory = memory

    @classmethod
    def of(cls, parameters: FittingParameters) -> "TabularMemory":
        return cls(parameters, {})

    def read(self, index: int) -> float:
        return self._memory.get(index, self._parameters.default_memory_value)

    def write(self, index: int, value: float) -> None:
        self._memory[index] = value

    def size(self) -> int:
        return len(self._memory)
