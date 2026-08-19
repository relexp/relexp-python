"""Plot smoke test for chapters.ch14's fitted-long-memory heat map
(``RunnerShallowPlannerFittedMemory.showMemory`` in Java).

Java reference: chapters.ch14's main runner
(C:\\JavaCode\\relexp-java\\src\\run\\java\\ch14\\RunnerShallowPlannerFittedMemory.java),
backed by ``FactoryPlotData.getGridData`` + XChart's
``HeatMapChartCreator``. No standalone Java test exists (the heat map is
built inline in the runner's ``main``, ch14-analysis.md section 8). Per
CLAUDE.md ("Prefer plotting functions that return figure or axes objects
so they can be tested"), this chapter's runner is assumed to delegate to
a small testable plotting function rather than inlining the chart-
building logic in ``run/ch14/runner_shallow_planner_fitted_memory.py``'s
``main`` -- matching chapter 11's/chapter 8's heat-map-plotter precedent
(``src/chapters/ch11/plotting/heat_maps_agent_plotter.py``,
``src/chapters/ch8/plotting/agent_parking_memory_heat_map_plotter.py``).

Behavior to preserve (ch14-analysis.md section 8): a single 2D heat map,
x-axis = "deltaX" (range ``[0, x_max]``), y-axis = "timeHit (s)" (range
``[0, time_max_hit_bottom]``), color = the memory's read at that
``(timeHit, deltaX)`` reduced state, title "Memory values".

Assumed module path: ``src/chapters/ch14/plotting/memory_heat_map_plotter.py``
(``plot_memory_heat_map(memory, settings, length=100) ->
matplotlib.axes.Axes``, built via ``ax.pcolormesh(x_data, y_data, grid)``
over ``FactoryPlotData``'s grid/axis data).
"""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from src.chapters.ch14.factory.factory_plot_data import get_grid_data
from src.chapters.ch14.factory.factory_pong_settings import create as create_pong_settings
from src.chapters.ch14.implem.pong_memory.long_memory_zero import LongMemoryZero
from src.chapters.ch14.plotting.memory_heat_map_plotter import plot_memory_heat_map

LENGTH = 10


@pytest.fixture
def settings():
    return create_pong_settings()


@pytest.fixture
def memory():
    return LongMemoryZero.create()


def test_plot_memory_heat_map_axis_labels_and_title(memory, settings):
    ax = plot_memory_heat_map(memory, settings, length=LENGTH)
    assert ax.get_xlabel() == "deltaX"
    assert ax.get_ylabel() == "timeHit (s)"
    assert ax.get_title() == "Memory values"


def test_plot_memory_heat_map_plotted_data_matches_grid_data(memory, settings):
    ax = plot_memory_heat_map(memory, settings, length=LENGTH)
    expected_grid = get_grid_data(memory, LENGTH, settings)

    mesh = ax.collections[0]
    plotted = np.asarray(mesh.get_array()).reshape(len(expected_grid), len(expected_grid[0]))

    assert plotted == pytest.approx(np.asarray(expected_grid))
