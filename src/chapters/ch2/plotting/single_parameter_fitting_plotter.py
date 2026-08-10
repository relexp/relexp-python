"""Plots convergence of a fitted scalar value, one line per learning rate."""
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
