"""Plot smoke tests for chapter 2.

Java references:
* chapters.ch2.plotting.SingleParameterFittingPlotter
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch2\\plotting\\SingleParameterFittingPlotter.java)
* chapters.ch2.factory.ManyLinesChartCreatorFactory (x-label "Iteration",
  y-label "w")
* run.ch2.RunnerSigmoidFunctionFitter / RunnerPlotSigma (inline chart
  building for the sigmoid-vs-fitted comparison; no direct Java class
  counterpart -- consolidated here into a small, testable plotting
  module per CLAUDE.md's "prefer plotting functions that return figure or
  axes objects" guidance).

Per CLAUDE.md and this agent's spec: verify plot MEANING (series count,
axis labels, legend, data correspondence), not exact pixels, and use a
non-interactive backend.

Expected API (this is the specification the plotting modules must
satisfy):

* ``single_parameter_fitting_plotter.plot_single_parameter_fitting(
      results: LearningRateFittingResults,
      learning_rates: list[float],
      ax: matplotlib.axes.Axes | None = None,
  ) -> matplotlib.axes.Axes``
  Adds one line per learning rate (x = iteration index 0..nof_iterations,
  y = fitted value), labelled with ``str(learning_rate)`` for the legend,
  sets xlabel "Iteration" and ylabel "w".

* ``sigmoid_fitting_plotter.plot_xy_line(
      x_list: list[float], y_list: list[float],
      ax: matplotlib.axes.Axes | None = None,
      xlabel: str = "x", ylabel: str = "y", label: str | None = None,
  ) -> matplotlib.axes.Axes``
  Generic single-line XY plot, reused both for the true sigmoid
  (RunnerPlotSigma) and the fitted/tabular approximation
  (RunnerSigmoidFunctionFitter).
"""
import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch2.factory.fitting_parameters_factory import produce_default
from src.chapters.ch2.factory.training_results_generator import get_training_results
from src.chapters.ch2.plotting.single_parameter_fitting_plotter import (
    plot_single_parameter_fitting,
)
from src.chapters.ch2.plotting.sigmoid_fitting_plotter import plot_xy_line
from src.core.util.math_util import sigmoid
from dataclasses import replace

LEARNING_RATES = [0.1, 0.2, 0.4, 0.8]


def _results(n=5):
    params = replace(produce_default(), nof_iterations=n)
    return get_training_results(params, LEARNING_RATES)


def test_single_parameter_plot_has_one_line_per_learning_rate():
    ax = plot_single_parameter_fitting(_results(5), LEARNING_RATES)
    assert len(ax.lines) == len(LEARNING_RATES)


def test_single_parameter_plot_lines_carry_correct_data():
    results = _results(5)
    ax = plot_single_parameter_fitting(results, LEARNING_RATES)
    for line, lr in zip(ax.lines, LEARNING_RATES):
        expected_y = results.get_outputs(lr)
        assert list(line.get_ydata()) == pytest.approx(expected_y)
        assert list(line.get_xdata()) == pytest.approx(list(range(len(expected_y))))


def test_single_parameter_plot_axis_labels():
    ax = plot_single_parameter_fitting(_results(5), LEARNING_RATES)
    assert ax.get_xlabel() == "Iteration"
    assert ax.get_ylabel() == "w"


def test_single_parameter_plot_legend_labels_are_learning_rate_strings():
    ax = plot_single_parameter_fitting(_results(5), LEARNING_RATES)
    legend = ax.get_legend()
    assert legend is not None
    legend_labels = [t.get_text() for t in legend.get_texts()]
    assert legend_labels == [str(lr) for lr in LEARNING_RATES]


def test_xy_line_plot_reproduces_supplied_sigmoid_data():
    xs = [-2.0, -1.0, 0.0, 1.0, 2.0]
    ys = [sigmoid(x) for x in xs]
    ax = plot_xy_line(xs, ys, xlabel="x", ylabel="y")
    assert len(ax.lines) == 1
    assert list(ax.lines[0].get_xdata()) == pytest.approx(xs)
    assert list(ax.lines[0].get_ydata()) == pytest.approx(ys)
    assert ax.get_xlabel() == "x"
    assert ax.get_ylabel() == "y"


def test_xy_line_plot_can_overlay_a_second_series_on_the_same_axes():
    """Educational purpose of this chapter's sigmoid charts: the fitted
    (staircase) curve is meant to be visually compared against the true
    sigmoid -- both must be plottable on one shared Axes."""
    xs = [-2.0, -1.0, 0.0, 1.0, 2.0]
    true_ys = [sigmoid(x) for x in xs]
    fitted_ys = [round(sigmoid(x), 1) for x in xs]  # stand-in for a staircase fit
    ax = plot_xy_line(xs, true_ys, label="true")
    plot_xy_line(xs, fitted_ys, ax=ax, label="fitted")
    assert len(ax.lines) == 2
