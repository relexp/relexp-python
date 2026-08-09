"""Generic single-line XY plotting, used for the sigmoid vs. fitted comparison.

Java references (inline chart-building, no dedicated class):
* run.ch2.RunnerSigmoidFunctionFitter
* run.ch2.RunnerPlotSigma
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch2\\RunnerSigmoidFunctionFitter.java,
 .../RunnerPlotSigma.java)

Both Java runners build a one-off XChart XY chart inline. This module
consolidates that into a small, reusable, testable Matplotlib plotting
function (per CLAUDE.md's "prefer plotting functions that return figure or
axes objects"), used both for the true sigmoid (RunnerPlotSigma) and the
tabular/fitted approximation (RunnerSigmoidFunctionFitter) so the two can be
overlaid on the same Axes for comparison.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt


def plot_xy_line(
    x_list: list[float],
    y_list: list[float],
    ax: matplotlib.axes.Axes | None = None,
    xlabel: str = "x",
    ylabel: str = "y",
    label: str | None = None,
) -> matplotlib.axes.Axes:
    if ax is None:
        _, ax = plt.subplots()

    ax.plot(x_list, y_list, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax
