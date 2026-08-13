""""Little filtering" progress-measure plot -- the same bucketed-window
mean+/-std mechanism as ch4's ``plot_progress_measure``, but with a much
larger window count, used for the SIZE_MEMORY panel so its (monotonically
non-decreasing) growth isn't smoothed away the way RETURN/N_STEPS are.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np

from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import RecorderProgressMeasures

MANY_WINDOWS = 100
EPISODE = "Episode"


def plot_progress_measure_no_filtering(recorder: RecorderProgressMeasures, measure: ProgressMeasureEnum,
                                        ax: matplotlib.axes.Axes | None = None) -> matplotlib.axes.Axes:
    if recorder.is_empty():
        raise ValueError("No training progress data to plot")

    if ax is None:
        _, ax = plt.subplots()

    y = np.asarray(recorder.trajectory(measure), dtype=float)
    n_windows = min(MANY_WINDOWS, len(y))
    edges = np.linspace(0, len(y), n_windows + 1, dtype=int)

    x_windowed, y_mean, y_std = [], [], []
    for i in range(n_windows):
        start, end = edges[i], max(edges[i + 1], edges[i] + 1)
        chunk = y[start:end]
        x_windowed.append((start + end - 1) / 2.0)
        y_mean.append(chunk.mean())
        y_std.append(chunk.std())

    x_windowed = np.array(x_windowed)
    y_mean = np.array(y_mean)
    y_std = np.array(y_std)

    ax.plot(x_windowed, y_mean, color="black")
    ax.fill_between(x_windowed, y_mean - y_std, y_mean + y_std, alpha=0.3, color="black")

    ax.set_xlabel(EPISODE)
    ax.set_ylabel(str(measure))
    return ax
