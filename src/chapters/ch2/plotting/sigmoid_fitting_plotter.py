"""Generic single-line XY plotting, used for the sigmoid vs. fitted comparison."""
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
