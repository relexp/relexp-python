"""Maps each learning rate to its fitted-value series over training iterations.

Java reference: chapters.ch2.domain.parameter_fitting.LearningRateFittingResults
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\domain\\parameter_fitting\\LearningRateFittingResults.java)

Thin wrapper around ``dict[float, list[float]]``. Kept as a small dedicated
type rather than a bare dict because it carries meaning (``add``/
``get_outputs``) and is consumed directly by the single-parameter plotter.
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
