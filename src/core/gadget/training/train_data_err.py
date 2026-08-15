"""Wraps a TrainData to relabel its per-sample scalar as an "error" rather
than a target "output", for consumers (weight updaters) that operate on
residuals rather than raw targets. Error and output are never both
present at once -- this is a semantic view over the same shape, not a
different data structure, and it delegates every operation to the
wrapped TrainData.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.gadget.training.train_data import TrainData


@dataclass
class TrainDataErr:
    train_data: TrainData

    @staticmethod
    def empty() -> "TrainDataErr":
        return TrainDataErr(TrainData.empty())

    @staticmethod
    def of(inputs: list[list[float]], errors: list[float]) -> "TrainDataErr":
        return TrainDataErr(TrainData(inputs=[list(row) for row in inputs], outputs=list(errors)))

    def inputs(self) -> list[list[float]]:
        return self.train_data.inputs

    def errors(self) -> list[float]:
        return self.train_data.outputs

    def inputs_as_list_list(self) -> list[list[float]]:
        return self.train_data.inputs_as_list_list()

    def add_list_in(self, input_: list[float], error: float) -> None:
        self.train_data.add_list_in(input_, error)

    def n_samples(self) -> int:
        return self.train_data.n_samples()

    def is_empty(self) -> bool:
        return self.train_data.is_empty()

    def input_as_list(self, i: int) -> list[float]:
        return self.train_data.input_as_list(i)

    def error(self, i: int) -> float:
        return self.train_data.output(i)

    def create_batch(self, k: int) -> "TrainDataErr":
        return TrainDataErr(self.train_data.create_batch(k))

    def __str__(self) -> str:
        return str(self.train_data)
