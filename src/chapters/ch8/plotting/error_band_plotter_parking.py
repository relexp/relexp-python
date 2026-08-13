"""Moving-average-based training-progress plot -- NOT the bucketed
mean/std band used elsewhere in the codebase (see
``chapters.ch4.plotting.progress_measures_plotter``). The "error" band is
``abs(moving_average(y) - y)``, itself smoothed with a second
moving-average pass of the same window length, so it reflects local
volatility around the trend rather than a statistical std across repeated
runs. One point is plotted per ORIGINAL data point (per step), since
moving-average filtering preserves input length.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch8.plotting.measures_parking_training_enum import MeasuresParkingTrainingEnum
from src.chapters.ch8.plotting.recorder_trainer_parking import RecorderTrainerParking
from src.core.gadget.math.moving_average import MovingAverage

X_LABEL = "Step"
N_WINDOWS_FILTERING = 10


def plot_error_band_parking(recorder: RecorderTrainerParking, measure: MeasuresParkingTrainingEnum,
                             n_windows: int = N_WINDOWS_FILTERING,
                             ax: matplotlib.axes.Axes | None = None) -> matplotlib.axes.Axes:
    if recorder.is_empty():
        raise ValueError("No training progress data to plot")

    if ax is None:
        _, ax = plt.subplots()

    y_data = recorder.trajectory(measure)
    length_window = max(1, len(y_data) // n_windows)
    y_filtered = _filter(y_data, length_window)
    err_data = [abs(f - y) for f, y in zip(y_filtered, y_data)]
    err_filtered = _filter(err_data, length_window)
    x_data = list(range(len(y_data)))

    ax.plot(x_data, y_filtered, color="black")
    ax.fill_between(
        x_data,
        [v - e for v, e in zip(y_filtered, err_filtered)],
        [v + e for v, e in zip(y_filtered, err_filtered)],
        alpha=0.3, color="black")
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(measure.description)
    return ax


def _filter(values: list[float], length_window: int) -> list[float]:
    return MovingAverage(length_window, values).get_filtered()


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
