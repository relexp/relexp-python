"""Default FittingParameters for chapter 2."""
from __future__ import annotations

from src.chapters.ch2.domain.fitting.fitting_parameters import FittingParameters


def produce_default() -> FittingParameters:
    return FittingParameters(
        learning_rate=0.1,
        nof_iterations=100,
        default_memory_value=0.0,
        range=10.0,
        delta_x=1.0,
        margin=0.2,
    )
