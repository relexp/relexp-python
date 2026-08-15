"""Thin wrapper over the shared moving-average error-band plotter for the
bandit trainer's per-measure training-progress charts (filtered or raw,
per ``ErrorBandPlotterBandit``'s ``ofFiltering``/``ofNoFiltering``).
"""
from __future__ import annotations

import matplotlib.axes

from src.chapters.ch10.bandit.domain.trainer.recorder_bandit import RecorderBandit
from src.chapters.ch10.plotting.measures_bandit_enum import MeasuresBanditEnum
from src.core.plotting_rl.error_band_moving_average import plot_error_band_moving_average

X_LABEL = "Episode"


def plot_error_band_bandit(
        recorder: RecorderBandit,
        measure: MeasuresBanditEnum,
        n_windows: int = 10,
        filter: bool = True,
        ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    if recorder.is_empty():
        raise ValueError("No training progress data to plot")

    y_data = recorder.trajectory(measure)
    return plot_error_band_moving_average(
        y_data, measure.description, x_label=X_LABEL, n_windows=n_windows, ax=ax, color="black", filter=filter)
