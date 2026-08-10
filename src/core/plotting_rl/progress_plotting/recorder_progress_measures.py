"""A recorder that accumulates one ``ProgressMeasures`` per episode.

Both chapter-4 trainers append to this per episode; ``trajectory(measure)``
extracts a per-measure list of floats for plotting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum
from src.core.plotting_rl.progress_plotting.progress_measures import ProgressMeasures

_EXTRACTORS: dict[ProgressMeasureEnum, Callable[[ProgressMeasures], float]] = {
    ProgressMeasureEnum.RETURN: lambda pm: pm.sum_rewards,
    ProgressMeasureEnum.N_STEPS: lambda pm: float(pm.n_steps),
    ProgressMeasureEnum.TD_ERROR: lambda pm: pm.td_error,
    ProgressMeasureEnum.TD_ERROR_CLIPPED: lambda pm: pm.td_error_clipped,
    ProgressMeasureEnum.GRADIENT_ACTOR_MEAN: lambda pm: pm.grad_mean,
    ProgressMeasureEnum.GRADIENT_ACTOR_MEAN_CLIPPED: lambda pm: pm.grad_mean_clipped,
    ProgressMeasureEnum.STD_ACTOR: lambda pm: pm.std_actor,
    ProgressMeasureEnum.TD_BEST_ACTION: lambda pm: pm.td_best_action,
    ProgressMeasureEnum.SIZE_MEMORY: lambda pm: float(pm.n_memory),
}


@dataclass
class RecorderProgressMeasures:
    measures_list: list[ProgressMeasures] = field(default_factory=list)

    @staticmethod
    def empty() -> "RecorderProgressMeasures":
        return RecorderProgressMeasures([])

    def add(self, pm: ProgressMeasures) -> None:
        self.measures_list.append(pm)

    def clear(self) -> None:
        self.measures_list.clear()

    def is_empty(self) -> bool:
        return len(self.measures_list) == 0

    def trajectory(self, measure: ProgressMeasureEnum) -> list[float]:
        if measure not in _EXTRACTORS:
            raise ValueError(f"Unknown name: {measure}")
        extractor = _EXTRACTORS[measure]
        return [extractor(pm) for pm in self.measures_list]
