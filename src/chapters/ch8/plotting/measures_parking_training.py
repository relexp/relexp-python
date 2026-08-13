"""One step's training-progress snapshot: step index, cumulative reward
sum, current running average-reward estimate, and cumulative mean
occupancy.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MeasuresParkingTraining:
    step: float
    sum_rewards: float
    reward_average: float
    n_occup_avg: float
