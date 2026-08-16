"""Tests for chapters.ch11's ``ChangingHorizonPlotter`` -- the chapter's
central "effect of step horizon" figure: average return vs. step horizon
N, with an error bar per point across repeated independent training runs.

Java reference: chapters.ch11.plotting.ChangingHorizonPlotter
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch11\\plotting\\ChangingHorizonPlotter.java).
No Java test exists for this class (ch11-analysis.md section 7); added
per CLAUDE.md/this agent's spec.

*** ERROR-BAR AMBIGUITY, RESOLVED HERE (ch11-analysis.md section 10) ***:
Java's ``XYSeries.addSeries(x, y, errArray)`` passes ``max - min`` directly
as XChart's per-point Y-error magnitude, which XChart renders as a
SYMMETRIC bar of that full magnitude in each direction (total bar height
``2*(max-min)``). This translation deliberately does NOT reproduce that
literal magnitude when using Matplotlib's ``errorbar(yerr=...)`` (which
is also symmetric-both-directions) -- it uses ``(max-min)/2`` so the
total bar height matches ``max-min`` (a standard "half-range" symmetric
error bar) rather than doubling it. This is a documented DESIGN CHOICE,
not a literal 1:1 port -- flagged explicitly per the analysis's
instruction to "decide explicitly (and document the choice)". If
chapter-converter/python-reviewer prefer literal Java parity instead,
this test (and the production ``plot_n_step_results`` it targets) should
both be updated together to use the raw ``max - min`` magnitude.

Assumed module path: ``src/chapters/ch11/plotting/changing_horizon_plotter.py``
(``plot_n_step_results(n_steps_list: list[int], results_by_n_steps:
dict[int, list[float]], ax=None) -> Axes`` -- ``results_by_n_steps`` maps
each step horizon to its list of repeated-run average-return values,
mirroring Java's ``ResultsNStep.resultMap``).
"""
import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch11.plotting.changing_horizon_plotter import plot_n_step_results

RESULTS = {
    1: [10.0, 20.0, 30.0],
    3: [40.0, 60.0, 44.0],
    5: [15.0, 25.0, 20.0],
}
N_STEPS_LIST = [1, 3, 5]


def test_plot_n_step_results_labels():
    ax = plot_n_step_results(N_STEPS_LIST, RESULTS)
    assert ax.get_xlabel() == "N - Step horizon"
    assert ax.get_ylabel() == "Average return"


def test_plot_n_step_results_has_no_legend():
    ax = plot_n_step_results(N_STEPS_LIST, RESULTS)
    assert ax.get_legend() is None


def test_plot_n_step_results_uses_a_scatter_style_no_connecting_line():
    ax = plot_n_step_results(N_STEPS_LIST, RESULTS)
    for line in ax.lines:
        assert line.get_linestyle() in ("None", "none", "")


def test_plot_n_step_results_y_values_are_the_per_horizon_averages():
    ax = plot_n_step_results(N_STEPS_LIST, RESULTS)
    container = ax.containers[0]
    y_data = list(container.lines[0].get_ydata())
    for i, n_steps in enumerate(N_STEPS_LIST):
        expected_mean = sum(RESULTS[n_steps]) / len(RESULTS[n_steps])
        assert y_data[i] == pytest.approx(expected_mean)


def test_plot_n_step_results_error_bars_are_half_the_max_minus_min_range():
    ax = plot_n_step_results(N_STEPS_LIST, RESULTS)
    container = ax.containers[0]
    # errorbar's y-error caps/bars are drawn via the second+ Line2D entries;
    # inspect the error-bar collection segments' half-heights directly.
    err_collection = container.lines[2][0]  # yerr LineCollection
    segments = err_collection.get_segments()
    for i, n_steps in enumerate(N_STEPS_LIST):
        expected_half_range = (max(RESULTS[n_steps]) - min(RESULTS[n_steps])) / 2
        low_y = segments[i][0][1]
        high_y = segments[i][1][1]
        assert (high_y - low_y) / 2 == pytest.approx(expected_half_range, abs=1e-6)
