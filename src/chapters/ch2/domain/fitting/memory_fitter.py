"""The delta-rule fitter at the heart of chapter 2.

Java reference: chapters.ch2.domain.fitting.MemoryFitterOutput
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\domain\\fitting\\MemoryFitterOutput.java)

Update rule, applied once per training sample per call to ``fit``:

    error = target - memory[bucket]
    memory[bucket] = memory[bucket] + learning_rate * error

Out-of-range handling is intentionally asymmetric (preserved from Java):
``fit`` silently skips samples whose input has no bucket (Java logs via
``java.util.logging`` and continues; here we simply skip -- no exception,
no bucket touched), whereas ``read`` raises ``ValueError`` for an input with
no bucket (Java: ``Preconditions.checkArgument``).

``ConditionalsUtil.executeOneOfTwo`` (Java ceremony for branching) is
translated as a plain ``if/else``, per ch2-analysis.md section 4/10.
"""
from __future__ import annotations

from src.chapters.ch2.domain.fitting.fitting_parameters import FittingParameters
from src.chapters.ch2.domain.fitting.tabular_memory import TabularMemory
from src.core.gadget.math.bucket_finder import BucketFinder
from src.core.gadget.training.train_data import TrainData


class MemoryFitterOutput:
    def __init__(
        self,
        bucket_finder: BucketFinder,
        memory: TabularMemory,
        parameters: FittingParameters,
    ) -> None:
        self.bucket_finder = bucket_finder
        self.memory = memory
        self.parameters = parameters

    @classmethod
    def of(cls, bucket_finder: BucketFinder, parameters: FittingParameters) -> "MemoryFitterOutput":
        return cls(bucket_finder, TabularMemory.of(parameters), parameters)

    def fit(self, data: TrainData) -> None:
        for i in range(data.n_samples()):
            in_ = data.input_as_list(i)[0]
            out = data.output(i)
            bucket = self.bucket_finder.get_bucket(in_)
            if bucket is not None:
                self._fit_memory_from_sample(bucket, out)
            # else: no bucket for `in_` -- Java logs and skips; we just skip.

    def _fit_memory_from_sample(self, bucket: int, out: float) -> None:
        error = out - self.memory.read(bucket)
        self.memory.write(bucket, self.memory.read(bucket) + self.parameters.learning_rate * error)

    def read(self, in_: float) -> float:
        bucket = self.bucket_finder.get_bucket(in_)
        if bucket is None:
            raise ValueError(f"Bucket not found for in: {in_}")
        return self.memory.read(bucket)
