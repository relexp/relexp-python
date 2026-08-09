"""Default FittingParameters for chapter 2.

Java reference: chapters.ch2.factory.FittingParametersFactory
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\factory\\FittingParametersFactory.java)
"""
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
