"""Thin wrapper over the shared moving-average error-band plotter for the
pendulum trainer's per-measure training-progress charts (matches chapter
10's ``error_band_plotter_bandit.py`` idiom).
"""
from __future__ import annotations

import matplotlib.axes

from src.chapters.ch12.plotting.measure_pendulum_enum import MeasurePendulumEnum
from src.chapters.ch12.plotting.recorder_trainer_pendulum import RecorderTrainerPendulum
from src.core.plotting_rl.error_band_moving_average import plot_error_band_moving_average

X_LABEL = "Episode"


def plot_error_band_pendulum(
        recorder: RecorderTrainerPendulum,
        measure: MeasurePendulumEnum,
        n_windows: int = 10,
        ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    if recorder.is_empty():
        raise ValueError("No training progress data to plot")

    y_data = recorder.trajectory(measure)
    return plot_error_band_moving_average(
        y_data, measure.description, x_label=X_LABEL, n_windows=n_windows, ax=ax, color="black")
