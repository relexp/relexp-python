"""Three running accumulators built once per training run, each a
DIFFERENT kind of aggregate despite looking superficially similar:
``reward_sum()`` is a plain cumulative sum over the whole (continuing)
run; ``reward_average()`` is an incremental average-reward estimate
encoded as a running SUM of small per-step increments
(``R_avg <- R_avg + increment``), not a mean; ``mean_n_occup()`` is a
genuine expanding-window mean (sum / count) over every occupancy value
added so far.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainingStats:
    _reward_sum: float = 0.0
    _reward_average: float = 0.0
    _n_occup_sum: float = 0.0
    _n_occup_count: int = 0

    @staticmethod
    def empty() -> "TrainingStats":
        return TrainingStats()

    def update(self, reward: float, delta_avg_reward: float, n_occupied: int) -> None:
        self._reward_sum += reward
        self._reward_average += delta_avg_reward
        self._n_occup_sum += n_occupied
        self._n_occup_count += 1

    def reward_sum(self) -> float:
        return self._reward_sum

    def reward_average(self) -> float:
        return self._reward_average

    def mean_n_occup(self) -> float:
        return self._n_occup_sum / self._n_occup_count if self._n_occup_count else 0.0
