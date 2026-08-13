"""Which ``MeasuresParkingTraining`` field a plot reads, with its axis
description. ``STEP`` is Java's ``EPISODE`` renamed -- it maps the step
index, not an episode (this task is continuing/non-episodic, and this
member is never actually plotted by the runner, same as ``RETURN``; only
``REWARD_AVG`` and ``NOCCUP_AVG`` are).
"""
from __future__ import annotations

from enum import Enum


class MeasuresParkingTrainingEnum(Enum):
    STEP = ("Step", lambda pm: pm.step)
    RETURN = ("Return", lambda pm: pm.sum_rewards)
    REWARD_AVG = ("Average reward", lambda pm: pm.reward_average)
    NOCCUP_AVG = ("Average n. occup", lambda pm: pm.n_occup_avg)

    def __init__(self, description: str, map_function) -> None:
        self.description = description
        self.map_function = map_function
