"""Plot smoke tests for chapter 7.

Java references:
* core.plotting_rl.progress_plotting.PlotterProgressMeasures
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\core\\plotting_rl\\progress_plotting\\PlotterProgressMeasures.java)
* chapters.ch7.plotter.ChartPlotterSafe
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch7\\plotter\\ChartPlotterSafe.java)

IMPORTANT CORRECTION to ch7-analysis.md section 8: the analysis describes
``PlotterProgressMeasures.plotAndSaveNoFiltering`` (used for the
``SIZE_MEMORY`` panel) as plotting "the raw per-episode trajectory...
explicitly *not* windowed/smoothed". Direct inspection of the actual Java
source (``PlotterProgressMeasures.java`` lines 49-55 and
``ErrorBandData.java``) shows this is NOT accurate: both
``plotAndSave`` and ``plotAndSaveNoFiltering`` route through the exact
same ``ErrorBandData.of(trajectory, nWindows)`` moving-average machinery
-- the ONLY difference is the window count (``N_WINDOWS=10`` for
"much filtering" vs. ``MANY_WINDOWS=100`` for "little filtering"). Neither
variant is literally unwindowed. This test file (and the interface it
specifies) follows the VERIFIED Java source rather than the analysis
note's stronger claim -- see ch7-test-notes.md for the full writeup of
this discrepancy.

Since ch4's existing ``plot_progress_measure`` already deliberately
simplifies Java's moving-average smoothing into a Matplotlib
bucketed-window mean+/-std band (ch4-analysis.md section 8, confirmed by
tests/chapters/ch4/test_plotting.py's docstring), staying consistent with
that established simplification, ``plot_progress_measure_no_filtering``
is specified here as the SAME bucketed-window mechanism with a much
larger window count (``MANY_WINDOWS = 100``) rather than a literal
one-point-per-episode plot -- "little filtering", not "no filtering".

Expected interface (ch7-analysis.md section 9, refined per the above):

* ``chapters.ch7.plotting.progress_measure_plotter_raw.plot_progress_measure_no_filtering(
  recorder, measure, ax=None) -> Axes`` -- x-label "Episode", y-label ==
  the measure's description, raises ``ValueError`` for an empty recorder
  (matching ch4's ``plot_progress_measure`` and Java's
  ``Preconditions.checkArgument(!recorder.isEmpty(), ...)``, present in
  BOTH Java methods), and uses a MUCH finer window count than
  ``plot_progress_measure`` for the same data.
* ``chapters.ch7.plotting.grid_plot_show_and_save_safe.show_and_save_plots(
  dependencies, recorder, file_name, nof_digits) -> list[Axes]`` -- policy
  + value heat maps (reusing ch4's ``GridAgentPlotter`` unchanged) plus
  RETURN/N_STEPS (windowed, via ch4's ``plot_progress_measure``) plus
  SIZE_MEMORY (little-filtering, via the new function above) -- 5 axes
  total, mirroring ``ChartPlotterSafe.showAndSavePlots``.
"""
import io

import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch4.plotting.progress_measures_plotter import N_WINDOWS, plot_progress_measure
from src.chapters.ch7.factory.trainer_dependency_safe_factory import treasure_for_test
from src.chapters.ch7.plotting.grid_plot_show_and_save_safe import show_and_save_plots
from src.chapters.ch7.plotting.progress_measure_plotter_raw import (
    MANY_WINDOWS,
    plot_progress_measure_no_filtering,
)
from src.core.plotting_rl.progress_plotting.progress_measure_enum import ProgressMeasureEnum
from src.core.plotting_rl.progress_plotting.progress_measures import ProgressMeasures
from src.core.plotting_rl.progress_plotting.recorder_progress_measures import RecorderProgressMeasures


# ---------------------------------------------------------------------------
# plot_progress_measure_no_filtering
# ---------------------------------------------------------------------------


@pytest.fixture
def size_memory_recorder():
    """A monotonically non-decreasing SIZE_MEMORY trajectory over 500
    episodes -- large enough that N_WINDOWS=10 vs. MANY_WINDOWS=100
    produce a materially different number of plotted points."""
    recorder = RecorderProgressMeasures.empty()
    for i in range(500):
        n_memory = min(i // 20, 9)  # grows in steps, plateaus at 9
        recorder.add(ProgressMeasures(sum_rewards=-1.0, n_steps=1, n_memory=n_memory))
    return recorder


def test_plot_progress_measure_no_filtering_raises_for_an_empty_recorder():
    empty_recorder = RecorderProgressMeasures.empty()
    with pytest.raises(ValueError):
        plot_progress_measure_no_filtering(empty_recorder, ProgressMeasureEnum.SIZE_MEMORY)


def test_plot_progress_measure_no_filtering_x_axis_is_labeled_episode(size_memory_recorder):
    ax = plot_progress_measure_no_filtering(size_memory_recorder, ProgressMeasureEnum.SIZE_MEMORY)
    assert ax.get_xlabel() == "Episode"


def test_plot_progress_measure_no_filtering_y_axis_uses_the_measures_description(size_memory_recorder):
    ax = plot_progress_measure_no_filtering(size_memory_recorder, ProgressMeasureEnum.SIZE_MEMORY)
    assert ax.get_ylabel() == "Memory size"


def test_plot_progress_measure_no_filtering_uses_many_more_windows_than_the_smoothed_variant():
    assert MANY_WINDOWS > N_WINDOWS


def test_plot_progress_measure_no_filtering_is_finer_grained_than_plot_progress_measure(size_memory_recorder):
    """The defining behavioral difference from the windowed RETURN/N_STEPS
    plot: for the same data, the little-filtering variant must resolve
    into (up to) MANY_WINDOWS points, strictly more than the windowed
    variant's (up to) N_WINDOWS points."""
    ax_windowed = plot_progress_measure(size_memory_recorder, ProgressMeasureEnum.SIZE_MEMORY)
    ax_no_filtering = plot_progress_measure_no_filtering(size_memory_recorder, ProgressMeasureEnum.SIZE_MEMORY)

    n_points_windowed = len(ax_windowed.lines[0].get_xdata())
    n_points_no_filtering = len(ax_no_filtering.lines[0].get_xdata())
    assert n_points_windowed == min(N_WINDOWS, 500)
    assert n_points_no_filtering == min(MANY_WINDOWS, 500)
    assert n_points_no_filtering > n_points_windowed


def test_plot_progress_measure_no_filtering_renders_without_raising(size_memory_recorder):
    ax = plot_progress_measure_no_filtering(size_memory_recorder, ProgressMeasureEnum.SIZE_MEMORY)
    buf = io.BytesIO()
    ax.figure.savefig(buf, format="png")
    assert buf.tell() > 0


# ---------------------------------------------------------------------------
# grid_plot_show_and_save_safe.show_and_save_plots
# ---------------------------------------------------------------------------


@pytest.fixture
def dependencies():
    return treasure_for_test()


@pytest.fixture
def recorder_with_data():
    recorder = RecorderProgressMeasures.empty()
    for i in range(30):
        recorder.add(ProgressMeasures(sum_rewards=-30.0 + i, n_steps=10, n_memory=min(i, 9)))
    return recorder


def test_show_and_save_plots_returns_five_axes(dependencies, recorder_with_data):
    axes = show_and_save_plots(dependencies, recorder_with_data, "safe_test", nof_digits=1)
    assert len(axes) == 5
    for ax in axes:
        assert ax.figure is not None


def test_show_and_save_plots_return_and_n_steps_panels_use_the_windowed_labels(dependencies, recorder_with_data):
    axes = show_and_save_plots(dependencies, recorder_with_data, "safe_test", nof_digits=1)
    y_labels = {ax.get_ylabel() for ax in axes}
    assert "Return" in y_labels
    assert "Number of steps" in y_labels


def test_show_and_save_plots_includes_a_memory_size_panel(dependencies, recorder_with_data):
    axes = show_and_save_plots(dependencies, recorder_with_data, "safe_test", nof_digits=1)
    y_labels = {ax.get_ylabel() for ax in axes}
    assert "Memory size" in y_labels


def test_show_and_save_plots_raises_for_an_empty_recorder(dependencies):
    empty_recorder = RecorderProgressMeasures.empty()
    with pytest.raises(ValueError):
        show_and_save_plots(dependencies, empty_recorder, "safe_test", nof_digits=1)


def test_show_and_save_plots_renders_without_raising(dependencies, recorder_with_data):
    axes = show_and_save_plots(dependencies, recorder_with_data, "safe_test", nof_digits=1)
    for ax in axes:
        buf = io.BytesIO()
        ax.figure.savefig(buf, format="png")
        assert buf.tell() > 0
