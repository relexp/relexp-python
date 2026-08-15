"""A mutable fixed-length vector of scalar weights, shared by both the
linear gradient-descent fitter and the RBF network's per-kernel weights
(a deliberate unification of two otherwise near-identical weight-vector
types -- see ch9-conversion-notes.md for the rationale).

``all_with_value`` accepts either a plain float (every weight gets the
same fixed value) or a zero-argument callable (invoked once per weight,
so e.g. a random initializer produces a different value per weight).
``get_array()`` always returns a defensive copy, never a live reference
to the backing list.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Union


@dataclass
class Weights:
    weights: list[float] = field(default_factory=list)

    @staticmethod
    def all_zero(size: int) -> "Weights":
        return Weights([0.0] * size)

    @staticmethod
    def all_with_value(size: int, value: Union[float, Callable[[], float]]) -> "Weights":
        supplier = value if callable(value) else (lambda: value)
        return Weights([supplier() for _ in range(size)])

    @staticmethod
    def of(values: list[float]) -> "Weights":
        return Weights(list(values))

    def get(self, index: int) -> float:
        self._validate_index(index)
        return self.weights[index]

    def set(self, index: int, value: float) -> None:
        self._validate_index(index)
        self.weights[index] = value

    def size(self) -> int:
        return len(self.weights)

    def get_array(self) -> list[float]:
        return list(self.weights)

    def set_weights(self, values: list[float]) -> None:
        if len(values) != self.size():
            raise ValueError("weights and values should have same length")
        self.weights = list(values)

    def _validate_index(self, index: int) -> None:
        if not (0 <= index < self.size()):
            raise IndexError("Non valid weight index")

    def __str__(self) -> str:
        return f"Weights{{weights={self.weights}}}"
