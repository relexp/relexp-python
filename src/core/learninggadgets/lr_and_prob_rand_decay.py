"""A pair of independent learning-rate / prob-random decay schedules.

Both schedules span the full episode count, since learning rate and
exploration decay episode-over-episode rather than step-over-step.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from src.core.gadget.math.logarithmic_decay import LogarithmicDecay
from src.core.gridrl.trainer_grid_parameters import TrainerGridParameters


@dataclass(frozen=True)
class LrAndProbRandDecay:
    lr_decay: LogarithmicDecay
    prob_decay: LogarithmicDecay

    @staticmethod
    def of(lr_decay: Union[LogarithmicDecay, TrainerGridParameters],
           prob_decay: LogarithmicDecay | None = None) -> "LrAndProbRandDecay":
        if isinstance(lr_decay, TrainerGridParameters):
            trainer_parameters = lr_decay
            lr_start, lr_end = trainer_parameters.learning_rate_start_and_end
            prob_start, prob_end = trainer_parameters.prob_random_action_start_and_end
            n_episodes = trainer_parameters.n_episodes
            return LrAndProbRandDecay(
                LogarithmicDecay(lr_start, lr_end, n_episodes),
                LogarithmicDecay(prob_start, prob_end, n_episodes),
            )
        return LrAndProbRandDecay(lr_decay, prob_decay)
