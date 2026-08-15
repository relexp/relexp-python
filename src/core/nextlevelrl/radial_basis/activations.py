"""Per-sample, per-kernel activation cache: one activation vector per
training example, refreshed by ``calculate_activations`` before every
weight-update pass.

Newly allocated example slots start as ``n_dim``-length zero vectors, but
that placeholder length has no lasting effect -- ``calculate_activations``
immediately overwrites each slot with a ``n_kernels``-length vector, which
is what every reader after that point actually sees.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.core.nextlevelrl.radial_basis.kernels import Kernels
    from src.core.gadget.training.train_data_err import TrainDataErr


@dataclass
class Activations:
    activations_all_examples: list[list[float]] = field(default_factory=list)
    n_dim: int = 0

    @staticmethod
    def of(n_examples: int, n_dim: int) -> "Activations":
        return Activations(Activations._create_example_list(n_examples, n_dim), n_dim)

    @staticmethod
    def empty(n_dim: int) -> "Activations":
        return Activations([], n_dim)

    @staticmethod
    def _create_example_list(n_examples: int, n_dim: int) -> list[list[float]]:
        return [[0.0] * n_dim for _ in range(n_examples)]

    def clear(self) -> None:
        self.activations_all_examples.clear()

    def reset(self, n_examples: int) -> None:
        self.clear()
        self.activations_all_examples = self._create_example_list(n_examples, self.n_dim)

    def calculate_activations(self, data: "TrainDataErr", kernels: "Kernels") -> None:
        if self.is_empty():
            raise ValueError("activations should not be empty")
        inputs = data.inputs()
        for i in range(len(inputs)):
            self.set(i, kernels.get_activation_of_single_input(inputs[i]))

    def is_empty(self) -> bool:
        return len(self.activations_all_examples) == 0

    def set(self, idx_sample: int, activations: list[float]) -> None:
        self.activations_all_examples[idx_sample] = activations

    def get(self, idx_sample: int, idx_kernel: int) -> float:
        return self.activations_all_examples[idx_sample][idx_kernel]

    def get_sample(self, idx_sample: int) -> list[float]:
        return self.activations_all_examples[idx_sample]

    def n_samples(self) -> int:
        return len(self.activations_all_examples)

    def n_kernels(self) -> int:
        if self.n_samples() == 0:
            raise ValueError("activations should not be empty")
        return len(self.activations_all_examples[0])
