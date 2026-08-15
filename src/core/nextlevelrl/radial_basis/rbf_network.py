"""Fits a set of RBF kernel weights to training data by batch gradient
descent. Unlike the linear fitter, ``fit(data, n_fits)`` does NOT
mini-batch internally -- every one of the ``n_fits`` inner update steps
uses the ENTIRE supplied ``TrainData``, and the running loss accumulator
is reset once per ``fit`` call, not once per inner step.

Errors are TD-clipped before being used to update weights (a no-op unless
a finite error bound was configured -- see ``TdErrorClipper``), and their
absolute values accumulate into the running loss reported by ``loss()``.
The array/list-of-Double distinction some Java call sites make
(``outPut`` vs. ``outPutListIn``) collapses into a single ``out_put``
method here, since Python has no such distinction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Union

from src.core.gadget.training.train_data import TrainData
from src.core.gadget.training.train_data_err import TrainDataErr
from src.core.gadget.training.weights import Weights
from src.core.nextlevelrl.radial_basis.activations import Activations
from src.core.nextlevelrl.radial_basis.kernels import Kernels
from src.core.nextlevelrl.radial_basis.td_error_clipper import TdErrorClipper
from src.core.nextlevelrl.radial_basis.weight_updater import WeightUpdater

NO_CLIP_BOUND = math.inf


@dataclass
class RbfNetwork:
    kernels: Kernels
    activations: Activations
    weights: Weights
    updater: WeightUpdater
    clipper: TdErrorClipper
    _loss_sum: float = field(default=0.0, repr=False)

    @staticmethod
    def of(kernels: Kernels, learning_rate: float, n_dim: int) -> "RbfNetwork":
        return RbfNetwork.of_with_value_supplier(kernels, learning_rate, lambda: 0.0, NO_CLIP_BOUND, n_dim)

    @staticmethod
    def of_with_value_supplier(
            kernels: Kernels,
            learning_rate: float,
            value_supplier: Union[float, Callable[[], float]],
            error_bound: float,
            n_dim: int,
    ) -> "RbfNetwork":
        return RbfNetwork(
            kernels=kernels,
            activations=Activations.empty(n_dim),
            weights=Weights.all_with_value(kernels.size(), value_supplier),
            updater=WeightUpdater.of(learning_rate),
            clipper=TdErrorClipper.of(error_bound),
        )

    def n_kernels(self) -> int:
        return self.kernels.size()

    def loss(self) -> float:
        return self._loss_sum / self.kernels.size()

    def set_weights(self, values: list[float]) -> None:
        self.weights.set_weights(values)

    def set_learning_rate(self, learning_rate: float) -> None:
        self.updater.set_learning_rate(learning_rate)

    def fit(self, data: TrainData, n_fits: int) -> None:
        self._loss_sum = 0.0
        for i in range(n_fits):
            print(i + 1, "of", n_fits)
            self._fit(data)

    def fit_from_errors(self, data: TrainDataErr, n_fits: int) -> None:
        self._loss_sum = 0.0
        for _ in range(n_fits):
            self._fit_from_errors(data)

    def n_clips(self) -> int:
        return self.clipper.n_clips()

    def error_list_size(self) -> int:
        return self.clipper.error_list_size()

    def out_put(self, input_: list[float]) -> float:
        return self._calc_output(self.get_activation(input_))

    def out_put_no_normalize(self, input_: list[float]) -> float:
        return self._calc_output(self.get_activation_no_normalize(input_))

    def get_activation(self, input_: list[float]) -> list[float]:
        return self.kernels.get_activation_of_single_input(input_)

    def get_activation_no_normalize(self, input_: list[float]) -> list[float]:
        return self.kernels.get_activation_of_single_input_no_normalize(input_)

    def copy_weights(self, other: "RbfNetwork") -> None:
        self.weights.set_weights(other.weights.get_array())

    def _fit(self, data: TrainData) -> None:
        errors = self._get_errors(data.inputs, data.outputs)
        errors_clipped = self.clipper.clip(errors)
        self._loss_sum += sum(abs(error) for error in errors_clipped)
        self._fit_from_errors(TrainDataErr.of(data.inputs, errors_clipped))

    def _fit_from_errors(self, data: TrainDataErr) -> None:
        n_inputs = data.n_samples()
        if data.is_empty():
            raise ValueError("data must not be empty")
        if n_inputs != self.activations.n_samples():
            self.activations = Activations.of(n_inputs, self.activations.n_dim)
        self.activations.calculate_activations(data, self.kernels)
        self.updater.update_weights(data, self.activations, self.weights)

    def _get_errors(self, inputs: list[list[float]], y_targets: list[float]) -> list[float]:
        return [y_targets[i] - self.out_put(inputs[i]) for i in range(len(inputs))]

    def _calc_output(self, activation: list[float]) -> float:
        return sum(self.weights.get(i) * activation[i] for i in range(self.weights.size()))
