from core.foundation.gadget.math.bucket_finder import BucketFinder
from core.foundation.gadget.training.train_data import TrainData
from chapters.ch2.domain.fitting.fitting_parameters import FittingParameters
from chapters.ch2.domain.fitting.tabular_memory import TabularMemory


class MemoryFitterOutput:
    def __init__(self, bucket_finder: BucketFinder, memory: TabularMemory, parameters: FittingParameters):
        self._bucket_finder = bucket_finder
        self._memory = memory
        self._parameters = parameters

    @staticmethod
    def of(bucket_finder: BucketFinder, parameters: FittingParameters) -> "MemoryFitterOutput":
        return MemoryFitterOutput(bucket_finder, TabularMemory.of(parameters), parameters)

    def fit(self, data: TrainData) -> None:
        for i in range(data.n_samples()):
            in_ = data.input_as_list(i)[0]
            out = data.output(i)
            self._fit_memory_from_sample(in_, out)

    def _fit_memory_from_sample(self, in_: float, out: float) -> None:
        bucket = self._bucket_finder.get_bucket(in_)
        if bucket is None:
            raise ValueError(f"Bucket not found for in: {in_}")
        error = out - self._memory.read(bucket)
        self._memory.write(bucket, self._memory.read(bucket) + self._parameters.learning_rate * error)

    def read(self, in_: float) -> float:
        bucket = self._bucket_finder.get_bucket(in_)
        if bucket is None:
            raise ValueError(f"Bucket not found for in: {in_}")
        return self._memory.read(bucket)
