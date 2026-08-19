"""The 2 measures plotted per training/execution run: total return and
total step count for one episode/trial.
"""
from __future__ import annotations

from enum import Enum

from src.chapters.ch14.plotting.measures_comb_lp import MeasuresCombLP


class MeasuresCombLPEnum(Enum):
    SUM_REWARDS = ("Return", lambda m: m.sum_rewards())
    N_STEPS = ("N. steps", lambda m: m.count_as_double())

    def __init__(self, description: str, map_function):
        self.description = description
        self.map_function = map_function

    def extract(self, measures: MeasuresCombLP) -> float:
        return self.map_function(measures)
