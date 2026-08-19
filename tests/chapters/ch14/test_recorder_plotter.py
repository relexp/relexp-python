"""Plot smoke tests for chapters.ch14's ``RecorderPlotter`` -- the
per-episode/trial stair-step progress charts (N. steps, Return).

Java reference: chapters.ch14.plotting.RecorderPlotter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\plotting\\RecorderPlotter.java).
No Java test exists for this class (ch14-analysis.md section 7/8). Per
CLAUDE.md ("Prefer plotting functions that return figure or axes objects
so they can be tested"), the assumed function below builds a small
synthetic ``Recorder`` directly rather than running a full training/
executor loop, matching the precedent in
``tests/chapters/ch12/test_trainer_plotter_pendulum.py`` and
``tests/chapters/ch12/test_pendulum_agent_memory_plotter.py``.

Behavior to preserve (ch14-analysis.md section 8):

* x-axis = plain episode/trial INDEX (``0, 1, 2, ...``), never wall-clock
  time or environment step count; x-axis label "Trial".
* y-axis = the measure's per-episode total, rendered as a STAIR/STEP plot
  (``where="post"``, each point held flat until the next x), y-axis label
  = the measure's description ("Return" / "N. steps").
* No title text (blank), no legend, single black series.

Assumed module path: ``src/chapters/ch14/plotting/recorder_plotter.py``
(``plot_measures(recorder, measures: list[MeasuresCombLPEnum]) ->
list[matplotlib.axes.Axes]``, one ``Axes`` per requested measure, in the
order requested).
"""
import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch14.plotting.measures_comb_lp import MeasuresCombLP
from src.chapters.ch14.plotting.measures_comb_lp_enum import MeasuresCombLPEnum
from src.chapters.ch14.plotting.recorder import Recorder
from src.chapters.ch14.plotting.recorder_plotter import plot_measures


@pytest.fixture
def recorder():
    recorder = Recorder.empty()
    for rewards in ([1.0, 2.0], [3.0], [-1.0, -1.0, 5.0]):
        measures = MeasuresCombLP.empty()
        for r in rewards:
            measures.add_reward(r)
        recorder.add(measures)
    return recorder


def test_plot_measures_returns_one_axes_per_requested_measure(recorder):
    axes = plot_measures(recorder, [MeasuresCombLPEnum.N_STEPS, MeasuresCombLPEnum.SUM_REWARDS])
    assert len(axes) == 2


def test_plot_measures_x_axis_is_labeled_trial(recorder):
    axes = plot_measures(recorder, [MeasuresCombLPEnum.N_STEPS])
    assert axes[0].get_xlabel() == "Trial"


def test_plot_measures_y_axis_label_matches_measure_description(recorder):
    n_steps_ax, sum_rewards_ax = plot_measures(
        recorder, [MeasuresCombLPEnum.N_STEPS, MeasuresCombLPEnum.SUM_REWARDS])
    assert n_steps_ax.get_ylabel() == "N. steps"
    assert sum_rewards_ax.get_ylabel() == "Return"


def test_plot_measures_has_no_legend(recorder):
    axes = plot_measures(recorder, [MeasuresCombLPEnum.SUM_REWARDS])
    assert axes[0].get_legend() is None


def test_plot_measures_plotted_data_matches_recorder_trajectory(recorder):
    """Compares only the PREFIX of the plotted x/y data against the raw
    trajectory: Java's StairDataGenerator.generateWithEndStep explicitly
    appends one extra (x, y) pair to visually extend the final step
    rightward past the last real episode/trial index -- an
    implementation may reasonably reproduce that literally, OR rely on
    matplotlib's native ``ax.step(..., where='post')`` (which does not
    need the manual duplication to render correctly) -- either is an
    acceptable translation of 'the same stair-step chart', so this test
    does not require an exact array-length match, only that the real
    data is present and in order."""
    axes = plot_measures(recorder, [MeasuresCombLPEnum.SUM_REWARDS])
    expected_y = recorder.trajectory(MeasuresCombLPEnum.SUM_REWARDS)

    line = axes[0].lines[0]
    y_data = list(line.get_ydata())
    x_data = list(line.get_xdata())

    assert len(x_data) >= len(expected_y)
    assert len(y_data) >= len(expected_y)
    assert x_data[:len(expected_y)] == pytest.approx(list(range(len(expected_y))))
    assert y_data[:len(expected_y)] == pytest.approx(expected_y)
