"""A gradient of a Gaussian policy's mean and log-std parameters.

``std`` here holds the gradient with respect to *log*-std, not std itself
(same naming as the Java source's ``MeanAndLogStd.logStd`` field, kept for
direct comparability). The Java ``MeanAndLogStd`` inner payload is folded
directly into this dataclass rather than ported as a separate wrapper.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.util.math_util import clip


@dataclass(frozen=True)
class GradientMeanAndLogStd:
    mean: float
    std: float

    @staticmethod
    def of(grad_mean: float, grad_log_std: float) -> "GradientMeanAndLogStd":
        return GradientMeanAndLogStd(grad_mean, grad_log_std)

    def clip(self, mean_max: float, log_std_max: float) -> "GradientMeanAndLogStd":
        return GradientMeanAndLogStd.of(
            clip(self.mean, -mean_max, mean_max),
            clip(self.std, -log_std_max, log_std_max),
        )
