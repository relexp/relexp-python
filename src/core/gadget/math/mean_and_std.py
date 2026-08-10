"""A (mean, standard deviation) pair.

Java reference: core.foundation.gadget.math.MeanAndStd
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\foundation\\gadget\\math\\MeanAndStd.java)

Trivial ``record(mean, std)`` with an ``of(mean, std)`` factory that
validates ``std >= 0``. Needed by the Road scenario's (possibly
stochastic) fail reward (``EnvironmentParametersRoad.rewardAtFailPos``,
ch4-analysis.md section 4).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MeanAndStd:
    mean: float
    std: float

    @staticmethod
    def of(mean: float, std: float) -> "MeanAndStd":
        if not std >= 0:
            raise ValueError("std must be non-negative")
        return MeanAndStd(mean, std)
