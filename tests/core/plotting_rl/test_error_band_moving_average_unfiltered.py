"""Tests for an EXTENSION to the existing (chapter-9-era)
``core.plotting_rl.error_band_moving_average.plot_error_band_moving_average``:
an unfiltered/raw-data variant needed by chapter 10.

Java references:
chapters.ch10.plotting.ErrorBandPlotterBandit / ErrorBandPlotterCannon
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\plotting\\ErrorBandPlotterBandit.java,
ErrorBandPlotterCannon.java) -- both expose ``ofFiltering(recorder, path,
addOn, nWindows)`` (the already-ported moving-average filtered band) AND
``ofNoFiltering(recorder, path, addOn)`` (raw ``y_data`` plotted directly,
with a zero-width band -- ``nWindows=1`` internally but unused since
``isFiltering=false``).

ch10-analysis.md section 4 flags this as "a natural, additive extension
of an already-shared core file, not new machinery": the existing
``plot_error_band_moving_average`` (in
``src/core/plotting_rl/error_band_moving_average.py``, confirmed present
per ch9-conversion-notes.md) only implements the filtered variant.

Assumed extension: add a ``filter: bool = True`` keyword parameter to
the existing ``plot_error_band_moving_average`` function. When
``filter=False``:
  * the plotted line is the RAW ``y_data`` (not its moving-average),
  * the shaded band has zero width (band == the line itself),
  * one point is still plotted per original data point,
  * ``n_windows`` is accepted but has no effect (matches Java's
    ``ofNoFiltering`` passing an internally-fixed, unused ``nWindows=1``).

This file does not re-test the already-covered filtered path -- only the
new ``filter=False`` behavior and that it does not regress the filtered
default.
"""
import matplotlib

matplotlib.use("Agg")

import pytest

from src.core.plotting_rl.error_band_moving_average import plot_error_band_moving_average


def test_unfiltered_plots_the_raw_y_data_unchanged():
    y_data = [0.0, 5.0, 1.0, 4.0, 2.0, 3.0]
    ax = plot_error_band_moving_average(y_data, "Probability left", filter=False)
    line = ax.lines[0]
    assert list(line.get_ydata()) == pytest.approx(y_data)
    assert list(line.get_xdata()) == pytest.approx(list(range(len(y_data))))


def test_unfiltered_band_has_zero_width():
    y_data = [0.0, 5.0, 1.0, 4.0, 2.0, 3.0]
    ax = plot_error_band_moving_average(y_data, "Grad. log left", filter=False)
    poly = ax.collections[0]
    # fill_between's PolyCollection: the filled region's vertical span at
    # each x should collapse to (essentially) zero when there is no band.
    verts = poly.get_paths()[0].vertices
    y_values = verts[:, 1]
    assert (y_values.max() - y_values.min()) == pytest.approx(
        max(y_data) - min(y_data), abs=1e-6
    )


def test_unfiltered_still_labels_axes():
    ax = plot_error_band_moving_average([1.0, 2.0, 3.0], "Return", x_label="Episode", filter=False)
    assert ax.get_xlabel() == "Episode"
    assert ax.get_ylabel() == "Return"


def test_filtered_default_behavior_is_unchanged_by_the_extension():
    """filter defaults to True -- existing chapter-8/9 callers that never
    pass the new keyword must keep getting the moving-average-filtered
    line, not the raw data."""
    y_data = [0.0, 10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0]
    ax = plot_error_band_moving_average(y_data, "y", n_windows=2)
    line = ax.lines[0]
    assert list(line.get_ydata()) != pytest.approx(y_data)  # smoothed, not raw
