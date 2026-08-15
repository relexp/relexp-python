"""Moving-average-based training-progress plot -- NOT the bucketed
mean/std band used elsewhere in the codebase (see
``chapters.ch4.plotting.progress_measures_plotter``). The "error" band is
``abs(moving_average(y) - y)``, itself smoothed with a second
moving-average pass of the same window length, so it reflects local
volatility around the trend rather than a statistical std across repeated
runs. One point is plotted per ORIGINAL data point (per step), since
moving-average filtering preserves input length.

The filtering itself is delegated to the shared, chapter-agnostic
``core.plotting_rl.error_band_moving_average`` helper (chapter 9 needs
the identical algorithm on a different data shape); this module only
adds the recorder/measure-specific empty-check and axis labeling.
"""
from __future__ import annotations

import matplotlib.axes

from src.chapters.ch8.plotting.measures_parking_training_enum import MeasuresParkingTrainingEnum
from src.chapters.ch8.plotting.recorder_trainer_parking import RecorderTrainerParking
from src.core.plotting_rl.error_band_moving_average import plot_error_band_moving_average

X_LABEL = "Step"
N_WINDOWS_FILTERING = 10


def plot_error_band_parking(recorder: RecorderTrainerParking, measure: MeasuresParkingTrainingEnum,
                             n_windows: int = N_WINDOWS_FILTERING,
                             ax: matplotlib.axes.Axes | None = None) -> matplotlib.axes.Axes:
    if recorder.is_empty():
        raise ValueError("No training progress data to plot")

    y_data = recorder.trajectory(measure)
    return plot_error_band_moving_average(
        y_data, measure.description, x_label=X_LABEL, n_windows=n_windows, ax=ax, color="black")


def plot_train_evolution(trainer, ax: matplotlib.axes.Axes | None = None) -> list[matplotlib.axes.Axes]:
    """The runner's training-evolution plot: REWARD_AVG and NOCCUP_AVG
    only (RETURN and STEP are defined on the enum but never plotted here,
    matching Java's TrainerPlotter). Each measure gets its own fresh Axes
    regardless of ``ax`` (two curves cannot meaningfully share one)."""
    recorder = trainer.recorder
    return [
        plot_error_band_parking(recorder, MeasuresParkingTrainingEnum.REWARD_AVG),
        plot_error_band_parking(recorder, MeasuresParkingTrainingEnum.NOCCUP_AVG),
    ]
