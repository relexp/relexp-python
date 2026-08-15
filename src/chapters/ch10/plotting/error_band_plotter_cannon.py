"""Thin wrapper over the shared moving-average error-band plotter for the
cannon trainer's per-measure training-progress charts (filtered or raw,
per ``ErrorBandPlotterCannon``'s ``ofFiltering``/``ofNoFiltering``).
"""
from __future__ import annotations

import matplotlib.axes

from src.chapters.ch10.cannon.domain.trainer.recorder_cannon import RecorderCannon
from src.chapters.ch10.plotting.measures_cannon_enum import MeasuresCannonEnum
from src.core.plotting_rl.error_band_moving_average import plot_error_band_moving_average

X_LABEL = "Episode"


def plot_error_band_cannon(
        recorder: RecorderCannon,
        measure: MeasuresCannonEnum,
        n_windows: int = 10,
        filter: bool = True,
        ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    if recorder.is_empty():
        raise ValueError("No training progress data to plot")

    y_data = recorder.trajectory(measure)
    return plot_error_band_moving_average(
        y_data, measure.description, x_label=X_LABEL, n_windows=n_windows, ax=ax, color="black", filter=filter)
