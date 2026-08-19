"""A plain list of ``MeasuresCombLP``, one per completed episode/trial.
``trajectory`` maps a measure's extractor over the whole list, i.e. one
scalar value (return or step count) per episode, in episode order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from src.chapters.ch14.plotting.measures_comb_lp import MeasuresCombLP
from src.chapters.ch14.plotting.measures_comb_lp_enum import MeasuresCombLPEnum


@dataclass
class Recorder:
    measures: List[MeasuresCombLP] = field(default_factory=list)

    @staticmethod
    def empty() -> "Recorder":
        return Recorder([])

    def is_empty(self) -> bool:
        return len(self.measures) == 0

    def add(self, measures: MeasuresCombLP) -> None:
        self.measures.append(measures)

    def trajectory(self, measure: MeasuresCombLPEnum) -> List[float]:
        return [measure.extract(m) for m in self.measures]
