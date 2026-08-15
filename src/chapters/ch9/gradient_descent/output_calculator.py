"""The linear model's forward pass: a dot product of the extracted
feature vector phi(x) and the current weight vector.

Named ``OutputCalculator`` (idiomatic Python capitalization) rather than
a literal spelling match of the Java source's unusual mid-word
capitalization.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch9.gradient_descent.phi_extractor import PhiExtractor
from src.core.gadget.training.weights import Weights


@dataclass
class OutputCalculator:
    phi_extractor: PhiExtractor

    @staticmethod
    def of(phi_extractor: PhiExtractor) -> "OutputCalculator":
        return OutputCalculator(phi_extractor)

    def output(self, weights: Weights, input_: list[float]) -> float:
        n_phis = self.phi_extractor.n_phis()
        return sum(
            self.phi_extractor.get_phi(input_, i) * weights.get(i)
            for i in range(n_phis)
        )
