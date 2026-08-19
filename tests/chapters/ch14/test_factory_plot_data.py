"""Tests for chapters.ch14's ``FactoryPlotData`` -- builds the
``(deltaX, timeHit)`` grid of long-memory reads used by the fitted-memory
heat map.

Java reference: chapters.ch14.factory.FactoryPlotData
(C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch14\\factory\\FactoryPlotData.java).
No Java test exists for this class (ch14-analysis.md section 7/8).

Behavior to preserve: ``x_data = linspace(0, x_max, length)`` (the deltaX
axis), ``y_data = linspace(0, time_max_hit_bottom, length)`` (the timeHit
axis); ``data[yi][xi] = memory.read(StateLongPong.of(time_hit=y_data[yi],
delta_x=x_data[xi]))`` -- ROW index = timeHit, COLUMN index = deltaX
(Java's ``double[row][col]`` convention, matching the heat map's
x-axis="deltaX"/y-axis="timeHit (s)" layout) -- do not transpose this.

Assumed module path: ``src/chapters/ch14/factory/factory_plot_data.py``
(``get_grid_data(memory, length, settings) -> list[list[float]]``,
``get_x_data(length, settings) -> list[float]``,
``get_y_data(length, settings) -> list[float]``).
"""
import pytest

from src.chapters.ch14.factory.factory_plot_data import get_grid_data, get_x_data, get_y_data
from src.chapters.ch14.factory.factory_pong_settings import create as create_pong_settings
from src.chapters.ch14.implem.pong.state_long_pong import StateLongPong


class _RecordingMemory:
    """Reads back whatever (time_hit, delta_x) it was asked for, encoded
    as a single float, so the grid's row/column axis assignment can be
    checked precisely without depending on a real RBF fit."""

    def read(self, state_long: StateLongPong) -> float:
        return state_long.time_hit * 1000 + state_long.delta_x


@pytest.fixture
def settings():
    return create_pong_settings()


def test_get_x_data_spans_zero_to_x_max(settings):
    length = 10
    x_data = get_x_data(length, settings)
    assert len(x_data) == length
    assert x_data[0] == pytest.approx(0.0)
    assert x_data[-1] == pytest.approx(settings.x_max())


def test_get_y_data_spans_zero_to_time_max_hit_bottom(settings):
    length = 10
    y_data = get_y_data(length, settings)
    assert len(y_data) == length
    assert y_data[0] == pytest.approx(0.0)
    assert y_data[-1] == pytest.approx(settings.time_max_hit_bottom())


def test_get_grid_data_shape_matches_requested_length(settings):
    length = 4
    grid = get_grid_data(_RecordingMemory(), length, settings)
    assert len(grid) == length
    assert all(len(row) == length for row in grid)


def test_get_grid_data_row_index_is_time_hit_column_index_is_delta_x(settings):
    """Pins the axis convention explicitly (ch14-analysis.md section 8):
    swapping this would silently transpose the plotted heat map."""
    length = 5
    x_data = get_x_data(length, settings)
    y_data = get_y_data(length, settings)
    grid = get_grid_data(_RecordingMemory(), length, settings)

    for yi, time_hit in enumerate(y_data):
        for xi, delta_x in enumerate(x_data):
            expected = time_hit * 1000 + delta_x
            assert grid[yi][xi] == pytest.approx(expected)
