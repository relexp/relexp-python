"""A scalar "single memory cell" fitter -- a special case of MemoryFitterOutput.

Java reference: chapters.ch2.impl.parameter_fitting.FitterSingleParameter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\impl\\parameter_fitting\\FitterSingleParameter.java)

Built over a single infinite bucket (Java: ``BucketFinder.of(Range.openClosed(
-inf, inf), 1)``; here: ``BucketFinder.open_closed(-inf, inf, 1)``), so every
finite input value maps to the same bucket regardless of its value -- this
fitter is literally a special case of the bucketed delta-rule fitter, not a
separate implementation.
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
