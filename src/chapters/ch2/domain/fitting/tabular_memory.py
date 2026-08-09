"""Discrete/tabular memory: bucket index -> value, with a default fallback.

Java reference: chapters.ch2.domain.fitting.TabularMemory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\domain\\fitting\\TabularMemory.java)

Used primarily by MemoryFitterOutput to hold the fitted delta-rule values,
one per bucket. Unseen buckets read back as ``parameters.default_memory_value``
rather than raising (Java: ``memory.getOrDefault(index, defaultMemoryValue)``).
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
