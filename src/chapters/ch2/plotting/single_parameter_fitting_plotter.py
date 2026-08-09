"""Plots convergence of a fitted scalar value, one line per learning rate.

Java references:
* chapters.ch2.plotting.SingleParameterFittingPlotter
* chapters.ch2.factory.ManyLinesChartCreatorFactory (x-label "Iteration",
  y-label "w")
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\plotting\\SingleParameterFittingPlotter.java,
 .../factory/ManyLinesChartCreatorFactory.java)

Java builds the chart via an XChart ``ManyLinesChartCreator``/
``SwingWrapper`` and saves a PNG under a ``.properties``-configured path.
This translation drops the XChart-specific chart-building/config plumbing
(per CLAUDE.md's "translate what the plot represents, not the API") and
exposes a single Matplotlib plotting function that returns the ``Axes`` it
drew on, so it's directly testable.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch2.domain.parameter_fitting.learning_rate_fitting_results import (
    LearningRateFittingResults,
)


def plot_single_parameter_fitting(
    results: LearningRateFittingResults,
    learning_rates: list[float],
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    if ax is None:
        _, ax = plt.subplots()

    for learning_rate in learning_rates:
        outputs = results.get_outputs(learning_rate)
        ax.plot(range(len(outputs)), outputs, label=str(learning_rate))

    ax.set_xlabel("Iteration")
    ax.set_ylabel("w")
    ax.legend()
    return ax
