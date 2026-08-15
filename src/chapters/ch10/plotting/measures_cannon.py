"""One training-step snapshot of the cannon trainer's observable
quantities (baseline-subtracted return, baseline, fired angle, resulting
distance, grad-log values, and the pre-update policy mean/std), the
source data for every cannon plot.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.chapters.ch10.cannon.domain.trainer.experience_cannon import ExperienceCannon
from src.core.gadget.math.mean_and_std import MeanAndStd
from src.core.nextlevelrl.gradient.gradient_mean_and_log_std import GradientMeanAndLogStd


@dataclass(frozen=True)
class MeasuresCannon:
    return_minus_base: float
    base: float
    angle: float
    distance: float
    grad_log_z_mean: float
    grad_log_z_std: float
    mean: float
    std: float

    @staticmethod
    def get_measures(
            g_minus_base: float,
            base: float,
            experience: ExperienceCannon,
            grad_log: GradientMeanAndLogStd,
            mean_and_std: MeanAndStd,
    ) -> "MeasuresCannon":
        return MeasuresCannon(
            return_minus_base=g_minus_base,
            base=base,
            angle=experience.action,
            distance=experience.step_return.distance,
            grad_log_z_mean=grad_log.mean,
            grad_log_z_std=grad_log.std,
            mean=mean_and_std.mean,
            std=mean_and_std.std,
        )
