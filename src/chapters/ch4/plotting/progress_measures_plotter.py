"""Smoothed RETURN / TD-error training-progress curves.

Java reference: core.plotting_rl.progress_plotting.PlotterProgressMeasures,
ErrorBandData
(C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\plotting_rl\\progress_plotting\\
 PlotterProgressMeasures.java, ErrorBandData.java)

Java windows the raw per-episode trajectory into ``N_WINDOWS=10`` points
via a moving average, then plots each windowed point with an error band
(the moving-average filter applied twice: once to get the smoothed
y-values, once to the |smoothed - raw| deltas to get an error band width).
The exact XChart error-band smoothing implementation is a chapter-
converter judgment call to simplify (ch4-analysis.md section 8) --
translated here as a straightforward rolling-window mean +/- std band in
Matplotlib, which preserves the same OBSERVABLE contract and educational
meaning (a smoothed learning-progress curve with a visible spread band)
without porting XChart/``MovingAverage``/``ErrorBandCreator`` machinery
that has no Python equivalent.

Preserves: x-axis = "Episode", y-axis = the measure's description string
(``ProgressMeasureEnum.description``), and raises (``ValueError``,
mirroring Java's ``Preconditions.checkArgument(!recorder.isEmpty(), ...)``)
if the recorder has no data to plot.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np

from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import (
    RecorderProgressMeasures,
)

N_WINDOWS = 10
EPISODE = "Episode"


def plot_progress_measure(recorder: RecorderProgressMeasures, measure: ProgressMeasureEnum,
                           ax: matplotlib.axes.Axes | None = None) -> matplotlib.axes.Axes:
    if recorder.is_empty():
        raise ValueError("No training progress data to plot")

    if ax is None:
        _, ax = plt.subplots()

    y = np.asarray(recorder.trajectory(measure), dtype=float)
    n_windows = min(N_WINDOWS, len(y))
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
