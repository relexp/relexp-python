"""A pair of independent step/episode counters, capped per training run.

Java reference: core.learninggadgets.StepAndEpisCounter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\learninggadgets\\StepAndEpisCounter.java)

    of(trainerParameters) = of(
        Counter.ofMaxCount(trainerParameters.nStepsMax()),
        Counter.ofMaxCount(trainerParameters.nEpisodes()))
"""
from __future__ import annotations

from dataclasses import dataclass

from src.core.gadget.cond.counter import Counter
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters


@dataclass
class StepAndEpisCounter:
    step_counter: Counter
    epis_counter: Counter

    @staticmethod
    def of(trainer_parameters: TrainerGridParameters) -> "StepAndEpisCounter":
        return StepAndEpisCounter(
            Counter.of_max_count(trainer_parameters.n_steps_max),
            Counter.of_max_count(trainer_parameters.n_episodes),
        )

    def n_episodes(self) -> int:
        return self.epis_counter.count

    def n_steps(self) -> int:
        return self.step_counter.count

    def is_steps_not_exceeded(self) -> bool:
        return self.step_counter.is_not_exceeded()

    def is_epis_not_exceeded(self) -> bool:
        return self.epis_counter.is_not_exceeded()
