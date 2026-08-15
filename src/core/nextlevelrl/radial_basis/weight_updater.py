"""Batch-gradient-descent weight update for an RBF network: one gradient
component per kernel, ``mean(error * activation)`` averaged over the
batch, ADDED (not subtracted) to that kernel's current weight -- the same
plus-sign convention as the linear fitter's weight update, since
``gradient = error * activation`` is already the negative of the squared
error's derivative.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.core.nextlevelrl.radial_basis.activations import Activations
    from src.core.gadget.training.train_data_err import TrainDataErr
    from src.core.gadget.training.weights import Weights


@dataclass
class WeightUpdater:
    learning_rate: float

    @staticmethod
    def of(learning_rate: float) -> "WeightUpdater":
        return WeightUpdater(learning_rate)

    def set_learning_rate(self, learning_rate: float) -> None:
        self.learning_rate = learning_rate

    def update_weights(self, data: "TrainDataErr", activations: "Activations", weights: "Weights") -> None:
        self._validate(data, weights, activations)
        gradient = self._weight_gradient_from_errors(data, activations)
        for i in range(weights.size()):
            weights.set(i, weights.get(i) + self.learning_rate * gradient[i])

    def _weight_gradient_from_errors(self, data: "TrainDataErr", activations: "Activations") -> list[float]:
        n_kernels = activations.n_kernels()
        return [self._gradient_element(data, activations, idx_kernel) for idx_kernel in range(n_kernels)]

    @staticmethod
    def _gradient_element(data: "TrainDataErr", activations: "Activations", idx_kernel: int) -> float:
        n_examples = data.n_samples()
        total = 0.0
        for idx_example in range(n_examples):
            total += data.error(idx_example) * activations.get(idx_example, idx_kernel)
        return total / n_examples

    @staticmethod
    def _validate(data: "TrainDataErr", weights: "Weights", activations: "Activations") -> None:
        if weights.size() != activations.n_kernels():
            raise ValueError(
                "weights and nKernels should have same length, "
                f"nWeights = {weights.size()}, nKernels = {activations.n_kernels()}"
            )
        if data.n_samples() != activations.n_samples():
            raise ValueError("data and activations should have same length")
