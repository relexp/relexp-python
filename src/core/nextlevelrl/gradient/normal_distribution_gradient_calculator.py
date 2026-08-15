"""Policy-gradient formulas for a Gaussian(mean, std) policy.

``gradient(action, mean, std)`` returns ``(grad_mean, grad_log_std)`` for
the log-probability of ``action`` under the distribution, with the
denominator ``std**2`` floored at ``smallest_denom`` to avoid the gradient
blowing up toward infinity when std is very small.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NormalDistributionGradientCalculator:
    SMALLEST_DENOM = 1e-2

    smallest_denom: float = SMALLEST_DENOM

    @staticmethod
    def of(smallest_denom: float) -> "NormalDistributionGradientCalculator":
        return NormalDistributionGradientCalculator(smallest_denom)

    def gradient(self, action: float, mean: float, std: float) -> tuple[float, float]:
        denom = max(std ** 2, self.smallest_denom)
        grad_mean = (action - mean) / denom
        grad_log_std = (action - mean) ** 2 / denom - 1.0
        return grad_mean, grad_log_std
