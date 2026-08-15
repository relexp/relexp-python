"""Orchestrates fitting a linear model to training data by batch gradient
descent: holds the data, the weight updater, the weights being learned,
and the output calculator. ``fit_and_return_error_per_epoch`` records the
mean absolute error over the FULL data set, evaluated against a fixed
reference captured once, BEFORE each epoch's weight update -- so its
first entry is the untrained (all-zero-weight) error and it has exactly
``n_epochs`` entries, not ``n_epochs + 1``.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch9.gradient_descent.output_calculator import OutputCalculator
from src.chapters.ch9.gradient_descent.phi_extractor import PhiExtractor
from src.chapters.ch9.gradient_descent.weight_updater_linear import WeightUpdaterLinear
from src.core.gadget.training.train_data import TrainData
from src.core.gadget.training.weights import Weights


@dataclass
class LinearFitter:
    data: TrainData
    updater: WeightUpdaterLinear
    weights: Weights
    calculator: OutputCalculator

    @staticmethod
    def of(data: TrainData, phi_extractor: PhiExtractor, learning_rate: float) -> "LinearFitter":
        return LinearFitter(
            data=data,
            updater=WeightUpdaterLinear.of(learning_rate, phi_extractor),
            weights=Weights.all_zero(phi_extractor.n_phis()),
            calculator=OutputCalculator.of(phi_extractor),
        )

    def fit(self, n_epochs: int, batch_size: int) -> None:
        self._validate_fit(n_epochs, batch_size)
        for _ in range(n_epochs):
            self.updater.update_weights(self.data.create_batch(batch_size), self.weights)

    def fit_and_return_error_per_epoch(self, n_epochs: int, batch_size: int) -> list[float]:
        self._validate_fit(n_epochs, batch_size)
        errors: list[float] = []
        out_ref = list(self.data.outputs)
        for _ in range(n_epochs):
            errors.append(self._err_avg(out_ref))
            self.updater.update_weights(self.data.create_batch(batch_size), self.weights)
        return errors

    def calc_outputs(self, inputs: list[list[float]]) -> list[float]:
        return [self.calc_out(input_) for input_ in inputs]

    def calc_out(self, input_: list[float]) -> float:
        return self.calculator.output(self.weights, input_)

    def _err_avg(self, out_ref: list[float]) -> float:
        out = self.calc_outputs(self.data.inputs_as_list_list())
        diffs_abs = [abs(o - ref) for o, ref in zip(out, out_ref)]
        return sum(diffs_abs) / len(diffs_abs)

    def _validate_fit(self, n_epochs: int, batch_size: int) -> None:
        if n_epochs <= 0:
            raise ValueError("nEpochs should be > 0")
        if self.data.n_samples() < batch_size:
            raise ValueError("nSamples should be >= batchSize")
