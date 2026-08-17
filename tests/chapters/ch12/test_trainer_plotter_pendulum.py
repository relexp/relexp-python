"""Plot smoke tests for chapters.ch12's ``TrainerPlotter`` (pendulum
training-progress curves, the action-values-at-reference-state chart, and
the single-evaluation-trajectory charts).

Java reference: chapters.ch12.plotting_invpend.TrainerPlotter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch12\\plotting_invpend\\TrainerPlotter.java).
No Java test exists (ch12-analysis.md section 7/8). Per CLAUDE.md
("Prefer plotting functions that return figure or axes objects so they
can be tested"), assumed functions take a RECORDER directly (not a full
trainer/evaluator object), matching chapter 11's
``plot_progress_measures(recorder, ...)`` precedent
(``tests/chapters/ch11/test_lunar_trainer_plotter.py``) -- this lets the
tests below build small synthetic recorders directly instead of running
full training, for speed and determinism.

Three chart groups (ch12-analysis.md section 8):

1. Training-progress error-band charts: one per measure in
   {RETURN, TIME, LOSS}, x-axis "Episode".
2. Action-values-at-(0,0) chart: 3 lines (ccw, n, cw) on ONE chart, NOT
   error-banded, x-axis "Episode", y-axis "Value", WITH a legend -- the
   chapter's key "does the agent learn N is best when already balanced"
   diagnostic.
3. Single-evaluation-trajectory charts: theta / torque / angular speed
   vs. time, 3 SEPARATE charts, x-axis "Time (ms)" (milliseconds, per
   ``MeasuresPendulumSimulationEnum.TIME_MS = time*1000``), NO legend
   (``showLegend=false`` in Java's ``createChartCreatorForEvaluator``).

Assumed module paths: ``src/chapters/ch12/plotting/recorder_trainer_pendulum.py``
(``RecorderTrainerPendulum.empty()``, ``.add(measures)``),
``src/chapters/ch12/plotting/measures_pendulum_training.py``
(``MeasuresPendulumTraining(episode, sum_rewards, loss, q0ccw, q0n, q0cw,
time, n_steps)``),
``src/chapters/ch12/plotting/measure_pendulum_enum.py``
(``MeasurePendulumEnum`` -- see ``test_trainer_pendulum.py``),
``src/chapters/ch12/plotting/recorder_pendulum_measure.py``
(``RecorderPendulumMeasure.empty()``, ``.add(measures)``),
``src/chapters/ch12/plotting/measures_pendulum_simulation.py``
(``MeasuresPendulumSimulation(time, angle, angular_speed, torque)`` or
equivalent -- derived fields like ``time_in_millis``/``angle_in_degrees``
computed by the enum's map function, per Java),
``src/chapters/ch12/plotting/measures_pendulum_simulation_enum.py``
(``MeasuresPendulumSimulationEnum`` with ``TIME_MS``, ``ANGLE_DEG``,
``ANGULAR_SPEED_DEG``, ``TORQUE``),
``src/chapters/ch12/plotting/trainer_plotter_pendulum.py``
(``plot_train_evolution(recorder, n_windows=10) -> list[Axes]`` (3 axes:
RETURN, TIME, LOSS), ``plot_action_values_at_origin(recorder) -> Axes``,
``plot_evaluation_trajectory(evaluator_recorder) -> tuple[Axes, Axes, Axes]``
(theta_ax, torque_ax, spd_ax)).
"""
import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch12.plotting.measure_pendulum_enum import MeasurePendulumEnum
from src.chapters.ch12.plotting.measures_pendulum_simulation import MeasuresPendulumSimulation
from src.chapters.ch12.plotting.measures_pendulum_training import MeasuresPendulumTraining
from src.chapters.ch12.plotting.recorder_pendulum_measure import RecorderPendulumMeasure
from src.chapters.ch12.plotting.recorder_trainer_pendulum import RecorderTrainerPendulum
from src.chapters.ch12.plotting.trainer_plotter_pendulum import (
    plot_action_values_at_origin,
    plot_evaluation_trajectory,
    plot_train_evolution,
)


@pytest.fixture
def training_recorder():
    r = RecorderTrainerPendulum.empty()
    for i in range(20):
        r.add(MeasuresPendulumTraining(
            episode=i, sum_rewards=-float(i), loss=1.0 / (i + 1),
            q0ccw=-0.1 * i, q0n=0.05 * i, q0cw=-0.05 * i,
            time=i * 0.1, n_steps=i))
    return r


@pytest.fixture
def evaluation_recorder():
    r = RecorderPendulumMeasure.empty()
    for i in range(15):
        r.add(MeasuresPendulumSimulation(
            time=i * 0.01, angle=0.01 * i, angular_speed=0.02 * i, torque=0.0))
    return r


# ---------------------------------------------------------------------------
# Training-progress error-band charts
# ---------------------------------------------------------------------------


def test_plot_train_evolution_returns_three_axes_for_return_time_loss(training_recorder):
    axes = plot_train_evolution(training_recorder, n_windows=3)
    assert len(axes) == 3


def test_plot_train_evolution_axes_are_labeled_episode_on_x(training_recorder):
    axes = plot_train_evolution(training_recorder, n_windows=3)
    for ax in axes:
        assert ax.get_xlabel() == "Episode"


# ---------------------------------------------------------------------------
# Action-values-at-(0,0) chart -- 3 lines, one chart, with legend
# ---------------------------------------------------------------------------


def test_plot_action_values_at_origin_has_three_lines(training_recorder):
    ax = plot_action_values_at_origin(training_recorder)
    assert len(ax.lines) == 3


def test_plot_action_values_at_origin_labels_axes_and_legend(training_recorder):
    ax = plot_action_values_at_origin(training_recorder)
    assert ax.get_xlabel() == "Episode"
    assert ax.get_ylabel() == "Value"
    legend = ax.get_legend()
    assert legend is not None
    labels = {text.get_text().lower() for text in legend.get_texts()}
    assert labels == {"ccw", "n", "cw"}


def test_plot_action_values_at_origin_series_match_the_recorded_trajectories(training_recorder):
    ax = plot_action_values_at_origin(training_recorder)
    expected = {
        "ccw": training_recorder.trajectory(MeasurePendulumEnum.Q0CCW),
        "n": training_recorder.trajectory(MeasurePendulumEnum.Q0N),
        "cw": training_recorder.trajectory(MeasurePendulumEnum.Q0CW),
    }
    plotted = {line.get_label().lower(): list(line.get_ydata()) for line in ax.lines}
    for name, values in expected.items():
        assert plotted[name] == pytest.approx(values)


# ---------------------------------------------------------------------------
# Single-evaluation-trajectory charts -- 3 separate, no legend, time in ms
# ---------------------------------------------------------------------------


def test_plot_evaluation_trajectory_returns_three_separate_axes(evaluation_recorder):
    theta_ax, torque_ax, spd_ax = plot_evaluation_trajectory(evaluation_recorder)
    assert theta_ax is not torque_ax
    assert torque_ax is not spd_ax


def test_plot_evaluation_trajectory_x_axis_is_time_in_milliseconds(evaluation_recorder):
    theta_ax, torque_ax, spd_ax = plot_evaluation_trajectory(evaluation_recorder)
    for ax in (theta_ax, torque_ax, spd_ax):
        assert "ms" in ax.get_xlabel().lower()


def test_plot_evaluation_trajectory_has_no_legend(evaluation_recorder):
    theta_ax, torque_ax, spd_ax = plot_evaluation_trajectory(evaluation_recorder)
    for ax in (theta_ax, torque_ax, spd_ax):
        assert ax.get_legend() is None
