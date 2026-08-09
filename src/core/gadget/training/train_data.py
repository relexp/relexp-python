"""A collection of training samples: input vectors paired with scalar outputs.

Java reference: core.foundation.gadget.training.TrainData
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\training\\TrainData.java)

Only the subset chapter 2 needs is translated here (per
translation/ch2-analysis.md section 4): ``empty``, ``add_list_in``,
``n_samples``, ``input_as_list``, ``output``. ``create_batch`` depends on
``RandUtil.randomIndices``, which is unused by chapter 2 and intentionally
not translated in this pass; ``clear``/``to_string`` are likewise omitted
as unused Java ceremony -- add them if a later chapter needs them.

The Java class is a record wrapping ``List<double[]>`` + ``List<Double>``;
here that's a small mutable dataclass over plain Python lists.
"""
from __future__ import annotations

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

    def _validate_index(self, i: int) -> None:
        if not (0 <= i < self.n_samples()):
            raise IndexError("index out of bounds")
