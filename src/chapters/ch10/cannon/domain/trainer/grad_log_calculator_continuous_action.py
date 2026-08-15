"""Thin wrapper around
``core.nextlevelrl.gradient.NormalDistributionGradientCalculator``,
constructed with the smallest-denominator floor from
``TrainerParametersCannon.denom_min_grad_log``.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.cannon.domain.trainer.trainer_parameters_cannon import TrainerParametersCannon
from src.core.gadget.math.mean_and_std import MeanAndStd
from src.core.nextlevelrl.gradient.gradient_mean_and_log_std import GradientMeanAndLogStd
from src.core.nextlevelrl.gradient.normal_distribution_gradient_calculator import (
    NormalDistributionGradientCalculator,
)


@dataclass
class GradLogCalculatorContinuousAction:
    calculator: NormalDistributionGradientCalculator

    @staticmethod
    def of(tp: TrainerParametersCannon) -> "GradLogCalculatorContinuousAction":
        return GradLogCalculatorContinuousAction(
            NormalDistributionGradientCalculator.of(tp.denom_min_grad_log))

    def grad_log(self, action: float, mean_and_std: MeanAndStd) -> GradientMeanAndLogStd:
        grad_mean, grad_log_std = self.calculator.gradient(action, mean_and_std.mean, mean_and_std.std)
        return GradientMeanAndLogStd.of(grad_mean, grad_log_std)
