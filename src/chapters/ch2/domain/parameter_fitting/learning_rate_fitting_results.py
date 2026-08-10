"""Maps each learning rate to its fitted-value series over training iterations.

Thin wrapper around ``dict[float, list[float]]``, consumed by the
single-parameter plotter.
"""
from __future__ import annotations


class LearningRateFittingResults:
    def __init__(self, results: dict[float, list[float]]) -> None:
        self._results = results

    @classmethod
    def empty(cls) -> "LearningRateFittingResults":
        return cls({})

    def add(self, learning_rate: float, outputs: list[float]) -> None:
        self._results[learning_rate] = outputs

    def get_outputs(self, learning_rate: float) -> list[float] | None:
        return self._results.get(learning_rate)
