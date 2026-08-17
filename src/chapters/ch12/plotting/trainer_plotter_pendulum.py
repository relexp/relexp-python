"""Training-progress charts, the action-values-at-reference-state
diagnostic, and the single-evaluation-trajectory charts.
"""
from __future__ import annotations

import matplotlib.axes
import matplotlib.pyplot as plt

from src.chapters.ch12.plotting.error_band_plotter_pendulum import plot_error_band_pendulum
from src.chapters.ch12.plotting.measure_pendulum_enum import MeasurePendulumEnum
from src.chapters.ch12.plotting.measures_pendulum_simulation_enum import MeasuresPendulumSimulationEnum
from src.chapters.ch12.plotting.recorder_pendulum_measure import RecorderPendulumMeasure
from src.chapters.ch12.plotting.recorder_trainer_pendulum import RecorderTrainerPendulum

TRAIN_EVOLUTION_MEASURES = (MeasurePendulumEnum.RETURN, MeasurePendulumEnum.TIME, MeasurePendulumEnum.LOSS)


def plot_train_evolution(
        recorder: RecorderTrainerPendulum, n_windows: int = 10,
) -> list[matplotlib.axes.Axes]:
    return [plot_error_band_pendulum(recorder, measure, n_windows=n_windows) for measure in TRAIN_EVOLUTION_MEASURES]


def plot_action_values_at_origin(recorder: RecorderTrainerPendulum) -> matplotlib.axes.Axes:
    episodes = recorder.trajectory(MeasurePendulumEnum.EPISODE)
    _, ax = plt.subplots()
    ax.plot(episodes, recorder.trajectory(MeasurePendulumEnum.Q0CCW), label="ccw")
    ax.plot(episodes, recorder.trajectory(MeasurePendulumEnum.Q0N), label="n")
    ax.plot(episodes, recorder.trajectory(MeasurePendulumEnum.Q0CW), label="cw")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Value")
    ax.legend()
    return ax


def plot_evaluation_trajectory(
        evaluator_recorder: RecorderPendulumMeasure,
) -> tuple[matplotlib.axes.Axes, matplotlib.axes.Axes, matplotlib.axes.Axes]:
    time_ms = evaluator_recorder.trajectory(MeasuresPendulumSimulationEnum.TIME_MS)

    theta_ax = _plot_one(time_ms, evaluator_recorder.trajectory(MeasuresPendulumSimulationEnum.ANGLE_DEG),
                          "Theta (deg)")
    torque_ax = _plot_one(time_ms, evaluator_recorder.trajectory(MeasuresPendulumSimulationEnum.TORQUE),
                           "Torque (Nm)")
    spd_ax = _plot_one(
        time_ms, evaluator_recorder.trajectory(MeasuresPendulumSimulationEnum.ANGULAR_SPEED_DEG),
        "Angular speed (deg/s)")
    return theta_ax, torque_ax, spd_ax


def _plot_one(x_data: list[float], y_data: list[float], title: str) -> matplotlib.axes.Axes:
    _, ax = plt.subplots()
    ax.plot(x_data, y_data)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(title)
    ax.set_title(title)
    return ax
