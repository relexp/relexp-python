"""One training-epoch snapshot of the neural bandit trainer's observable
quantities -- the source data for the bandit's error-band plots.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MeasuresBanditNeural:
    loss: float
    value_left: float
    value_right: float
