"""Tests for chapters.ch10.plotting.ErrorBandPlotterCannon.

Java reference: chapters.ch10.plotting.ErrorBandPlotterCannon
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch10\\plotting\\ErrorBandPlotterCannon.java).

No direct Java test exists (ch10-analysis.md section 7). All of
``RunnerTrainerCannon``'s charts use the filtered variant (10 windows) --
RETURN_MINUS_BASE, BASE, ANGLE, DISTANCE, MEAN, STD (ch10-analysis.md
section 8), each on its own Axes, with ANGLE/MEAN/STD plotted in degrees
(MeasuresCannonEnum's own conversion, tested directly in
test_measures_cannon.py).

Assumed module path:
``src/chapters/ch10/plotting/error_band_plotter_cannon.py``, function
``plot_error_band_cannon(recorder, measure, n_windows=10, filter=True,
ax=None) -> Axes``.
"""
import math

import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch10.cannon.domain.trainer.recorder_cannon import RecorderCannon
from src.chapters.ch10.plotting.error_band_plotter_cannon import plot_error_band_cannon
from src.chapters.ch10.plotting.measures_cannon import MeasuresCannon
from src.chapters.ch10.plotting.measures_cannon_enum import MeasuresCannonEnum


@pytest.fixture
def recorder():
    r = RecorderCannon.empty()
    for i in range(20):
        angle = math.radians(30 + i * 0.1)
        r.add(MeasuresCannon(
            return_minus_base=-5.0 + i * 0.1, base=-4.0 + i * 0.05, angle=angle,
            distance=790.0 + i, grad_log_z_mean=0.01, grad_log_z_std=-0.02,
            mean=angle, std=0.05))
    return r


def test_plot_error_band_cannon_raises_on_empty_recorder():
    empty_recorder = RecorderCannon.empty()
    with pytest.raises(ValueError):
        plot_error_band_cannon(empty_recorder, MeasuresCannonEnum.DISTANCE)


def test_plot_error_band_cannon_distance_labels_axes(recorder):
    ax = plot_error_band_cannon(recorder, MeasuresCannonEnum.DISTANCE, n_windows=5)
    assert ax.get_xlabel() == "Episode"
    assert ax.get_ylabel() == "Distance (m)"


def test_plot_error_band_cannon_mean_plots_degrees_not_radians(recorder):
    """MEAN's mapFunction already converts to degrees (tested at the
    measures level in test_measures_cannon.py); this checks the whole
    plot pipeline surfaces degree-scale values, not radian-scale ones."""
    ax = plot_error_band_cannon(recorder, MeasuresCannonEnum.MEAN, filter=False)
    line = ax.lines[0]
    y_data = list(line.get_ydata())
    assert min(y_data) > 10  # radian-scale values (~0.5-0.6 rad) would fail this
    assert max(y_data) < 40


def test_plot_error_band_cannon_return_minus_base_matches_recorder_when_unfiltered(recorder):
    ax = plot_error_band_cannon(recorder, MeasuresCannonEnum.RETURN_MINUS_BASE, filter=False)
    line = ax.lines[0]
    expected = recorder.trajectory(MeasuresCannonEnum.RETURN_MINUS_BASE)
    assert list(line.get_ydata()) == pytest.approx(expected)
