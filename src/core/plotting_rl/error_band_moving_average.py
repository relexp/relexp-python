"""Generic moving-average-based error-band plot: NOT the bucketed
mean/std-over-a-swept-x-axis band used by the hyperparameter-sweep plots
elsewhere in this codebase -- a different algorithm entirely.

The plotted line is ``moving_average(y_data)``; the shaded band half-width
is ``abs(moving_average(y_data) - y_data)``, itself smoothed with a
second moving-average pass of the same window length, so it reflects
local volatility around the trend rather than a statistical spread across
repeated runs. One point is plotted per ORIGINAL data point, since
moving-average filtering preserves input length; the window length is
``max(1, len(y_data) // n_windows)``.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.core.gadget.math.moving_average import MovingAverage


def plot_error_band_moving_average(
        y_data: list[float],
        y_label: str,
        x_label: str = "Iteration",
        n_windows: int = 10,
        ax: matplotlib.axes.Axes | None = None,
        color: str = "black",
        filter: bool = True,
) -> matplotlib.axes.Axes:
    """``filter=False`` plots the raw ``y_data`` directly with a zero-width
    band (``n_windows`` is accepted but has no effect), matching the Java
    ``ErrorBandPlotterBandit``/``Cannon``'s ``ofNoFiltering`` variant."""
    if not y_data:
        raise ValueError("No data to plot")

    if ax is None:
        _, ax = plt.subplots()

    x_data = list(range(len(y_data)))

    if not filter:
        y_filtered = list(y_data)
        err_filtered = [0.0] * len(y_data)
    else:
        length_window = max(1, len(y_data) // n_windows)
        y_filtered = _filter(y_data, length_window)
        err_data = [abs(f - y) for f, y in zip(y_filtered, y_data)]
        err_filtered = _filter(err_data, length_window)

    ax.plot(x_data, y_filtered, color=color)
    ax.fill_between(
        x_data,
        [v - e for v, e in zip(y_filtered, err_filtered)],
        [v + e for v, e in zip(y_filtered, err_filtered)],
        alpha=0.3, color=color)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    return ax


def _filter(values: list[float], length_window: int) -> list[float]:
    return MovingAverage(length_window, values).get_filtered()
