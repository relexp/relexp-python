"""Thin wrapper over the shared moving-average error-band plotter for the
neural bandit trainer's per-measure charts (matches chapter 10's
``error_band_plotter_bandit.py`` idiom).
"""
from __future__ import annotations

import matplotlib.axes

from src.chapters.ch12.plotting.bandit_neural_recorder import BanditNeuralRecorder
from src.chapters.ch12.plotting.measures_bandit_neural_enum import MeasuresBanditNeuralEnum
from src.core.plotting_rl.error_band_moving_average import plot_error_band_moving_average

X_LABEL = "Episode"


def plot_error_band_bandit_neural(
        recorder: BanditNeuralRecorder,
        measure: MeasuresBanditNeuralEnum,
        n_windows: int = 10,
        ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    if recorder.is_empty():
        raise ValueError("No training progress data to plot")

    y_data = recorder.trajectory(measure)
    return plot_error_band_moving_average(
        y_data, measure.description, x_label=X_LABEL, n_windows=n_windows, ax=ax, color="black")
