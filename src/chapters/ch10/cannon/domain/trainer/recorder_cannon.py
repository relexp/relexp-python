"""Accumulates one ``MeasuresCannon`` snapshot per training step and maps
the recorded history into per-measure trajectories for plotting.

Java's ``addRecording`` also prints each measure to stdout for debugging;
dropped here since it has no return value or test dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.chapters.ch10.cannon.domain.trainer.experience_cannon import ExperienceCannon
from src.chapters.ch10.plotting.measures_cannon import MeasuresCannon
from src.chapters.ch10.plotting.measures_cannon_enum import MeasuresCannonEnum
from src.core.gadget.math.mean_and_std import MeanAndStd
from src.core.nextlevelrl.gradient.gradient_mean_and_log_std import GradientMeanAndLogStd


@dataclass
class RecorderCannon:
    measures: list[MeasuresCannon] = field(default_factory=list)

    @staticmethod
    def empty() -> "RecorderCannon":
        return RecorderCannon()

    def add(self, measures_cannon: MeasuresCannon) -> None:
        self.measures.append(measures_cannon)

    def add_recording(
            self,
            g_minus_base: float,
            base: float,
            experience: ExperienceCannon,
            grad_log: GradientMeanAndLogStd,
            mean_and_std: MeanAndStd,
    ) -> None:
        self.add(MeasuresCannon.get_measures(g_minus_base, base, experience, grad_log, mean_and_std))

    def is_empty(self) -> bool:
        return len(self.measures) == 0

    def trajectory(self, measure: MeasuresCannonEnum) -> list[float]:
        return [measure.map_function(m) for m in self.measures]

    def size(self) -> int:
        return len(self.measures)

    def clear(self) -> None:
        self.measures.clear()
