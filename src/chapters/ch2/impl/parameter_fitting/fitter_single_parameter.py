"""A scalar "single memory cell" fitter -- a special case of MemoryFitterOutput.

Built over a single infinite bucket, so every input maps to the same cell.
"""
from __future__ import annotations

from src.chapters.ch2.domain.fitting.fitting_parameters import FittingParameters
from src.chapters.ch2.domain.fitting.memory_fitter import MemoryFitterOutput
from src.core.gadget.math.bucket_finder import BucketFinder
from src.core.gadget.training.train_data import TrainData


class FitterSingleParameter:
    def __init__(self, fitter: MemoryFitterOutput) -> None:
        self._fitter = fitter

    @classmethod
    def of(cls, parameters: FittingParameters) -> "FitterSingleParameter":
        inf = float("inf")
        finder = BucketFinder.open_closed(-inf, inf, 1.0)
        fitter = MemoryFitterOutput.of(finder, parameters)
        return cls(fitter)

    def fit(self, data: TrainData) -> None:
        self._fitter.fit(data)

    def read(self, in_: float) -> float:
        return self._fitter.read(in_)
