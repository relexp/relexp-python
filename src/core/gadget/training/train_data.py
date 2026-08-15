"""A collection of training samples: input vectors paired with scalar outputs.

A small mutable dataclass wrapping parallel lists of inputs and outputs.
``create_batch`` samples UNIQUE indices without replacement (never a
contiguous slice, never a repeated index); with ``k == n_samples`` it
still reshuffles rather than returning the original order.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class TrainData:
    inputs: list[list[float]] = field(default_factory=list)
    outputs: list[float] = field(default_factory=list)

    @classmethod
    def empty(cls) -> "TrainData":
        """A fresh, empty ``TrainData`` (does not share state with other instances)."""
        return cls(inputs=[], outputs=[])

    def add_list_in(self, input_: list[float], output: float) -> None:
        self.inputs.append(list(input_))
        self.outputs.append(output)

    def n_samples(self) -> int:
        return len(self.inputs)

    def is_empty(self) -> bool:
        return self.n_samples() == 0

    def input_as_list(self, i: int) -> list[float]:
        self._validate_index(i)
        return self.inputs[i]

    def output(self, i: int) -> float:
        self._validate_index(i)
        return self.outputs[i]

    def create_batch(self, k: int) -> "TrainData":
        """A new ``TrainData`` holding ``k`` samples chosen at ``k`` unique
        random indices in ``[0, n_samples())`` (no replacement, no
        contiguous-slice guarantee)."""
        indices = random.sample(range(self.n_samples()), k)
        return TrainData(
            inputs=[self.inputs[i] for i in indices],
            outputs=[self.outputs[i] for i in indices],
        )

    def inputs_as_list_list(self) -> list[list[float]]:
        """All inputs as a fresh list of lists (a defensive copy, not a
        view into the live ``inputs`` field)."""
        return [list(row) for row in self.inputs]

    def _validate_index(self, i: int) -> None:
        if not (0 <= i < self.n_samples()):
            raise IndexError("index out of bounds")
