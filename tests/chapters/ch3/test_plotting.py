"""Plot smoke tests for chapter 3.

Java references:
* chapters.ch3.plotting.StateValueMemoryPlotter
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch3\\plotting\\StateValueMemoryPlotter.java)
* run.ch3.RunnerLogarithmicDecay's inline ``ManyLinesChartCreator`` usage
  (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch3\\RunnerLogarithmicDecay.java)
  -- no dedicated Java plotting class exists for this one (it's built
  inline in the runner via shared, not-yet-translated XChart
  infrastructure); consolidated here into a small, testable chapter-3
  plotting module per CLAUDE.md's "prefer plotting functions that return
  figure or axes objects" guidance and this codebase's established
  pattern (see tests/chapters/ch2/test_plotting.py).

Per CLAUDE.md and this agent's spec: verify plot MEANING (data
correspondence, axis labels, legend, rendering does not fail), not exact
pixels, using a non-interactive backend.

Expected API (this is the specification the plotting modules must
satisfy):

* ``state_value_memory_plotter.StateValueMemoryPlotter(memory,
  parameters).get_string_grid() -> list[list[str]]``
  A ``nRows x nCols`` grid of strings (row index = y, col index = x, per
  Java's ``valueData[y][x]``): ``"."`` for wall or terminal cells,
  otherwise ``memory.read(state)`` rounded to 2 decimal digits (Java:
  ``NumberFormatterUtil.getRoundedNumberAsString(value, 2)``) -- this is
  a TEXT-annotated heat map, not a bare numeric colormap.
* ``StateValueMemoryPlotter(memory, parameters).plot(ax=None) -> Axes``
  Renders the same grid as a Matplotlib heat map with per-cell text
  annotations.
* ``state_value_memory_plotter_factory.produce(parameters, memory) ->
  StateValueMemoryPlotter`` -- thin factory (mirrors
  ``StateValueMemoryPlotterFactory.produce``).
* ``logarithmic_decay_plotter.plot_logarithmic_decay(starts: list[float],
  out_end: float, iteration_end: int, ax=None) -> Axes``
  One line per starting value in ``starts``, x = iterations
  ``0..iteration_end-1`` (matches Java's
  ``ListCreatorUtil.createFromStartWithStepWithNofItems(0, 1,
  ITERATION_END)``, i.e. ``ITERATION_END`` points starting at 0), y =
  ``LogarithmicDecay.of(start, out_end, iteration_end).calc_out(t)``
  (Java re-uses ``ITERATION_END`` as BOTH the point count AND the decay's
  ``timeEnd`` -- preserved here rather than "fixed", per ch3-analysis.md
  section 10's general guidance to preserve observable Java behavior even
  where it looks like an off-by-one). Legend label per line is
  ``str(float(start))`` -- e.g. "90.0", not "90" -- matching Java's
  ``String.valueOf(double)`` on unboxed doubles from
  ``List.of(90d, 50d, 10d)`` EXACTLY (this corrects a simplification in
  ch3-analysis.md section 3's prose example, which wrote "90"/"50"/"10"
  without the trailing ".0"; the Java source at
  RunnerLogarithmicDecay.java line 44 is the authority and is what this
  test follows -- flagged as a documentation/analysis inconsistency in
  ch3-test-notes.md per this agent's instructions). x-axis label
  "Iteration", y-axis label "Learning rate (%)".
"""
import io

import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch3.factory.environment_parameters_splitting_factory import (
    produce as produce_parameters,
)
from src.chapters.ch3.factory.state_value_memory_plotter_factory import (
    produce as produce_plotter,
)
from src.chapters.ch3.plotting.logarithmic_decay_plotter import (
    plot_logarithmic_decay,
)
from src.core.gadget.math.logarithmic_decay import LogarithmicDecay
from src.core.gridrl.state_grid import StateGrid
from src.core.gridrl.state_value_memory_grid import StateValueMemoryGrid


# ---------------------------------------------------------------------------
# StateValueMemoryPlotter (heat map)
# ---------------------------------------------------------------------------


@pytest.fixture
def parameters():
    return produce_parameters()


@pytest.fixture
def memory():
    m = StateValueMemoryGrid.create_zero_default()
    m.write(StateGrid.of(2, 1), 0.4321)   # split state
    m.write(StateGrid.of(0, 1), 0.5)
    m.write(StateGrid.of(5, 2), 0.999)    # terminal goal -- must still show "." despite a written value
    return m


def test_string_grid_has_grid_shaped_dimensions(parameters, memory):
    plotter = produce_plotter(parameters, memory)
    grid = plotter.get_string_grid()
    assert len(grid) == 3          # nRows = posYMinMax.max + 1 = 3
    assert all(len(row) == 6 for row in grid)  # nCols = posXMinMax.max + 1 = 6


def test_wall_cells_are_dots(parameters, memory):
    plotter = produce_plotter(parameters, memory)
    grid = plotter.get_string_grid()
    for state in (StateGrid.of(0, 0), StateGrid.of(1, 0), StateGrid.of(0, 2),
                  StateGrid.of(1, 2), StateGrid.of(3, 1), StateGrid.of(4, 1), StateGrid.of(5, 1)):
        assert grid[state.y][state.x] == "."


def test_terminal_cells_are_dots_even_with_a_written_value(parameters, memory):
    plotter = produce_plotter(parameters, memory)
    grid = plotter.get_string_grid()
    assert grid[2][5] == "."  # (5,2), despite memory holding 0.999 there
    assert grid[0][5] == "."  # (5,0), never written -> also terminal -> "."


def test_open_cells_show_the_rounded_fitted_value(parameters, memory):
    plotter = produce_plotter(parameters, memory)
    grid = plotter.get_string_grid()
    assert grid[1][2] == "0.43"  # split state (2,1) -> 0.4321 rounded to 2dp
    assert grid[1][0] == "0.50"  # (0,1) -> 0.5


def test_open_unwritten_cells_show_the_default_value(parameters, memory):
    plotter = produce_plotter(parameters, memory)
    grid = plotter.get_string_grid()
    assert grid[1][1] == "0.00"  # (1,1), open, never written -> default 0.0


def test_plot_creates_a_text_annotation_per_grid_cell(parameters, memory):
    plotter = produce_plotter(parameters, memory)
    ax = plotter.plot()
    assert ax.figure is not None
    assert len(ax.texts) == 3 * 6


def test_plot_text_matches_string_grid_data(parameters, memory):
    """Plotted annotations must correspond exactly to get_string_grid's
    data -- catches a plotter that reads stale/differently-shaped data
    from the one it reports via get_string_grid."""
    plotter = produce_plotter(parameters, memory)
    grid = plotter.get_string_grid()
    ax = plotter.plot()
    plotted_texts = {t.get_text() for t in ax.texts}
    expected_texts = {cell for row in grid for cell in row}
    assert plotted_texts == expected_texts


def test_plot_renders_to_a_buffer_without_raising(parameters, memory):
    plotter = produce_plotter(parameters, memory)
    ax = plotter.plot()
    buf = io.BytesIO()
    ax.figure.savefig(buf, format="png")
    assert buf.tell() > 0


# ---------------------------------------------------------------------------
# Logarithmic decay line chart
# ---------------------------------------------------------------------------

STARTS = [90.0, 50.0, 10.0]
OUT_END = 0.01
ITERATION_END = 51  # small, for a fast test -- book-scale run uses 10_001


def test_decay_plot_has_one_line_per_start_value():
    ax = plot_logarithmic_decay(STARTS, OUT_END, ITERATION_END)
    assert len(ax.lines) == len(STARTS)


def test_decay_plot_x_axis_is_the_iteration_range():
    ax = plot_logarithmic_decay(STARTS, OUT_END, ITERATION_END)
    for line in ax.lines:
        assert list(line.get_xdata()) == pytest.approx(list(range(ITERATION_END)))


def test_decay_plot_y_data_matches_logarithmic_decay_values():
    ax = plot_logarithmic_decay(STARTS, OUT_END, ITERATION_END)
    for start, line in zip(STARTS, ax.lines):
        decay = LogarithmicDecay.of(start, OUT_END, ITERATION_END)
        expected = [decay.calc_out(t) for t in range(ITERATION_END)]
        assert list(line.get_ydata()) == pytest.approx(expected)


def test_decay_plot_legend_labels_match_java_string_value_of_double():
    """Java: `String.valueOf(start)` on a `double` -- "90.0", not "90"."""
    ax = plot_logarithmic_decay(STARTS, OUT_END, ITERATION_END)
    legend = ax.get_legend()
    assert legend is not None
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels == ["90.0", "50.0", "10.0"]


def test_decay_plot_axis_labels():
    ax = plot_logarithmic_decay(STARTS, OUT_END, ITERATION_END)
    assert ax.get_xlabel() == "Iteration"
    assert ax.get_ylabel() == "Learning rate (%)"


def test_decay_plot_renders_to_a_buffer_without_raising():
    ax = plot_logarithmic_decay(STARTS, OUT_END, ITERATION_END)
    buf = io.BytesIO()
    ax.figure.savefig(buf, format="png")
    assert buf.tell() > 0
