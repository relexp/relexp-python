"""Thin wrapper over the shared moving-average error-band plotter for the
neural regression demo's LOSS/PRED1/PRED10 training curves -- the same
filtering algorithm chapter 8's parking training-progress plots use (see
``src.core.plotting_rl.error_band_moving_average``).
"""
from __future__ import annotations

import matplotlib.axes

from src.chapters.ch9.plotting.measures_one_dim_regression_neural_enum import (
    MeasuresOneDimRegressionNeuralEnum,
)
from src.chapters.ch9.plotting.neural_one_dim_regression_recorder import (
    NeuralOneDimRegressionRecorder,
)
from src.core.plotting_rl.error_band_moving_average import plot_error_band_moving_average

X_LABEL = "Iteration"
N_WINDOWS_FILTERING = 10


def plot_error_band_neural_one_dim_regression(
        recorder: NeuralOneDimRegressionRecorder,
        measure: MeasuresOneDimRegressionNeuralEnum,
        n_windows: int = N_WINDOWS_FILTERING,
        ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    if not recorder.measures_list:
        raise ValueError("No training progress data to plot")

    y_data = recorder.trajectory(measure)
    return plot_error_band_moving_average(
        y_data, measure.description, x_label=X_LABEL, n_windows=n_windows, ax=ax, color="black")
