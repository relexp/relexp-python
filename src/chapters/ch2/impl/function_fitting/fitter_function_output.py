"""Bucketed function fitter: wraps MemoryFitterOutput with clipped reads.

``read`` can raise for out-of-range input; ``read_list`` clips each x
into range first, so it never raises.
"""
from __future__ import annotations

from src.chapters.ch2.domain.fitting.memory_fitter import MemoryFitterOutput
from src.chapters.ch2.domain.fitting.tabular_memory import TabularMemory
from src.core.gadget.training.train_data import TrainData
from src.core.util.math_util import clip


class FitterFunctionOutput:
    def __init__(self, fitter: MemoryFitterOutput) -> None:
        self._fitter = fitter

    @classmethod
    def of(cls, fitter: MemoryFitterOutput) -> "FitterFunctionOutput":
        return cls(fitter)

    def get_memory(self) -> TabularMemory:
        return self._fitter.memory

    def fit(self, data: TrainData) -> None:
        self._fitter.fit(data)

    def read(self, in_: float) -> float:
        return self._fitter.read(in_)

    def read_list(self, in_list: list[float]) -> list[float]:
        range_ = self._fitter.parameters.range
        margin = self._fitter.parameters.margin
        return [self._fitter.read(clip(x, -range_, range_ - margin)) for x in in_list]
