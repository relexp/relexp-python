"""Holds a list of feature functions applied to an input vector to build
the feature vector phi(x) for a linear model. ``RunnerLinearFitter``
configures a bias term (``lambda x: 1``) plus the identity feature
(``lambda x: x[0]``), giving a 1D-input, 2-weight linear model
``y = w0 + w1*x``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class PhiExtractor:
    function_list: list[Callable[[list[float]], float]] = field(default_factory=list)

    @staticmethod
    def empty() -> "PhiExtractor":
        return PhiExtractor([])

    @staticmethod
    def of(function_list: list[Callable[[list[float]], float]]) -> "PhiExtractor":
        return PhiExtractor(list(function_list))

    def add_function(self, fcn: Callable[[list[float]], float]) -> None:
        self.function_list.append(fcn)

    def n_phis(self) -> int:
        return len(self.function_list)

    def get_phi(self, input_: list[float], idx_dimension: int) -> float:
        if not (0 <= idx_dimension < len(self.function_list)):
            raise ValueError("Non valid dimension index")
        return self.function_list[idx_dimension](input_)
