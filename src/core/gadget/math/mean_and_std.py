"""A (mean, standard deviation) pair, with a factory validating ``std >= 0``."""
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
