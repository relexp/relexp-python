from core.foundation.gadget.math.bucket_finder import BucketFinder
from core.foundation.gadget.training.train_data import TrainData
from chapters.ch2.domain.fitting.fitting_parameters import FittingParameters
from chapters.ch2.domain.fitting.memory_fitter_output import MemoryFitterOutput


class FitterSingleParameter:
    def __init__(self, fitter: MemoryFitterOutput):
        self._fitter = fitter

    @staticmethod
    def of(parameters: FittingParameters) -> "FitterSingleParameter":
        finder = BucketFinder.of(float("-inf"), float("inf"), 1)
        fitter = MemoryFitterOutput.of(finder, parameters)
        return FitterSingleParameter(fitter)

    def fit(self, data: TrainData) -> None:
        self._fitter.fit(data)

    def read(self, in_: float) -> float:
        return self._fitter.read(in_)
