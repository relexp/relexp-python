"""Batch gradient descent for the linear model's weights, PLUS sign (not
minus): ``gradient[d] = mean_i(error[i] * phi(input[i])[d])`` is added
directly to ``weights[d]``, equivalent to the usual
``-learning_rate * d(loss)/dw`` form for squared error since
``error = target - prediction``.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch9.gradient_descent.output_calculator import OutputCalculator
from src.chapters.ch9.gradient_descent.phi_extractor import PhiExtractor
from src.core.gadget.training.train_data import TrainData
from src.core.gadget.training.weights import Weights


@dataclass
class WeightUpdaterLinear:
    learning_rate: float
    phi_extractor: PhiExtractor
    calculator: OutputCalculator

    @staticmethod
    def of(learning_rate: float, phi_extractor: PhiExtractor) -> "WeightUpdaterLinear":
        return WeightUpdaterLinear(learning_rate, phi_extractor, OutputCalculator.of(phi_extractor))

    def update_weights(self, data: TrainData, weights: Weights) -> None:
        if weights.size() != self.phi_extractor.n_phis():
            raise ValueError(
                "weights and nPhis should have same length, "
                f"nWeights = {weights.size()}, nPhis = {self.phi_extractor.n_phis()}"
            )
        errors = [
            data.output(i) - self.calculator.output(weights, data.input_as_list(i))
            for i in range(data.n_samples())
        ]
        gradient = self._weight_gradient_from_errors(data, errors)
        for i in range(weights.size()):
            weights.set(i, weights.get(i) + self.learning_rate * gradient[i])

    def _weight_gradient_from_errors(self, data: TrainData, errors: list[float]) -> list[float]:
        n_examples = data.n_samples()
        n_phis = self.phi_extractor.n_phis()
        gradient = [0.0] * n_phis
        for idx_dimension in range(n_phis):
            total = sum(
                errors[i] * self.phi_extractor.get_phi(data.input_as_list(i), idx_dimension)
                for i in range(n_examples)
            )
            gradient[idx_dimension] = total / n_examples
        return gradient
