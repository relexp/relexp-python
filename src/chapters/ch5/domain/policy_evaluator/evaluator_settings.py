"""Settings for one Monte Carlo policy-evaluation run: the decaying
learning-rate endpoints, discount factor, episode count, and (dice only)
the behavior policy's random-action probability.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.gadget.math.logarithmic_decay import LogarithmicDecay


@dataclass(frozen=True)
class EvaluatorSettings:
    learning_rate_start_end: tuple[float, float]
    gamma: float
    n_iterations: int
    prob_random_action: float = 0.0

    @staticmethod
    def of(learning_rate_start_end: tuple[float, float], gamma: float, n_iterations: int) -> "EvaluatorSettings":
        return EvaluatorSettings.of_random_action_also(learning_rate_start_end, gamma, n_iterations, 0.0)

    @staticmethod
    def of_random_action_also(
        learning_rate_start_end: tuple[float, float],
        gamma: float,
        n_iterations: int,
        prob_random_action: float,
    ) -> "EvaluatorSettings":
        return EvaluatorSettings(learning_rate_start_end, gamma, n_iterations, prob_random_action)

    def get_decaying_learning_rate(self) -> LogarithmicDecay:
        start, end = self.learning_rate_start_end
        return LogarithmicDecay.of(start, end, self.n_iterations)
