"""Immutable parameter bundle for the chapter 2 delta-rule fitters.

Java reference: chapters.ch2.domain.fitting.FittingParameters
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\domain\\fitting\\FittingParameters.java)

The Java type is a Lombok ``@Builder @With record`` -- immutable, with a
generated ``withX`` method per field. The Python translation is a frozen
dataclass; ``dataclasses.replace`` covers the ``withX`` use case (see
``TrainingResultsGenerator.getTrainingResults``'s ``par0.withLearningRate(lr)``,
translated as ``dataclasses.replace(par0, learning_rate=lr)``) without needing
bespoke ``with_*`` methods.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FittingParameters:
    learning_rate: float
    nof_iterations: int
    default_memory_value: float
    range: float
    delta_x: float
    margin: float  # just to make the chart look nice

    def get_x_list(self, n_points: int) -> list[float]:
        """Evenly spaced x-values over ``[-range, range + margin]``.

        Mirrors ``ListCreatorUtil.createFromStartToEndWithNofItems(-range,
        range + margin, nPoints)``: inclusive start/end, ``n_points == 0``
        yields ``[]``, ``n_points == 1`` yields ``[-range]`` -- both of
        which ``numpy.linspace`` already handles natively.
        """
        return list(np.linspace(-self.range, self.range + self.margin, n_points))
