"""Plot smoke tests for chapter 5.

Java references:
* chapters.ch5.factory.HeatMapWithTextFactoryWalk / HeatMapWithTextFactoryDice
  (C:\\JavaCode\\relexp-java\\src\\main\\java\\chapters\\ch5\\factory\\HeatMapWithTextFactoryWalk.java,
   HeatMapWithTextFactoryDice.java)
* run.ch5.RunnerPolicyEvaluationDice's inline MovingAverage-smoothed
  error line chart, and run.ch5.RunnerPlotErrorVersusIterationForSplittingPath's
  two-line MC-vs-TD comparison
  (C:\\JavaCode\\relexp-java\\src\\run\\java\\ch5\\RunnerPolicyEvaluationDice.java,
   RunnerPlotErrorVersusIterationForSplittingPath.java)

No dedicated Java plotting-unit-test class exists for any of these (they
are exercised only by running the full runners); per CLAUDE.md and this
agent's spec, verify plot MEANING (data correspondence, axis labels,
legend, rendering doesn't fail) using a non-interactive backend, not
exact pixels -- following the established pattern from
tests/chapters/ch3/test_plotting.py and tests/chapters/ch4/test_plotting.py.

Per ch5-analysis.md section 8: the Java walk heat map uses an unusual
``x + (y-1)*100`` cell-indexing trick purely to visually pad a true
single row of data with two blank rows above/below for framing. This is
Java-plotting-API ceremony, not meaningful data (CLAUDE.md: "translate
what the Java plot represents, not the API"), so the target Python API
below renders the same MEANING -- one row of per-position values, x=1..5
-- via a straightforward single-row layout, without reproducing the
+/-100 encoding trick.

Expected Python shape (this is the specification the plotting modules
must satisfy):

* ``chapters.ch5.plotting.heat_map_walk``:
  - ``get_value_row(memory, parameters) -> list[str]`` -- one entry per
    x in ``range(parameters.x_min, parameters.x_max + 1)``: ``"."`` if
    unwritten (walls/fail/terminal positions are never written by MC --
    see test_state_policy_evaluation_mc.py), else the memory value
    rounded to 2 decimals.
  - ``plot_walk_values(memory, parameters, ax=None) -> Axes`` -- a
    single-row text-annotated heat map of the same data.
* ``chapters.ch5.plotting.heat_map_dice``:
  - ``get_value_grid(state_action_memory, action, sum_range=(0,6),
    count_range=(0,1)) -> list[list[str]]`` -- rows=count, cols=sum;
    ``"."`` for ``(sum,count)`` combinations where
    ``StateDice(sum,count).is_valid()`` is False, else the state-action
    value rounded to 2 decimals.
  - ``plot_dice_values(state_action_memory, action, ax=None) -> Axes``.
* ``chapters.ch5.plotting.error_vs_iteration_plotter``:
  - ``plot_error_vs_iteration(error_list, window_length, ax=None) ->
    Axes`` -- one line, ``MovingAverage(window_length)``-smoothed,
    x=index, y=smoothed error.
  - ``plot_mc_vs_td_error(error_list_mc, error_list_td, window_length,
    ax=None) -> Axes`` -- two lines, labeled "Monte carlo" and "Policy
    evaluation" (matching Java's exact legend strings, per
    ch5-analysis.md section 8), each independently smoothed.
"""
import io

import matplotlib

matplotlib.use("Agg")

import pytest

from src.chapters.ch5.factory.grid_parameters_walk_factory import (
    produce as produce_walk_parameters,
)
from src.chapters.ch5.implem.dice.action_dice import ActionDice
from src.chapters.ch5.implem.dice.state_action_memory_dice import (
    StateActionMemoryDice,
)
from src.chapters.ch5.implem.dice.state_dice import StateDice
from src.chapters.ch5.implem.walk.memory_walk import MemoryWalk
from src.chapters.ch5.implem.walk.state_walk import StateWalk
from src.chapters.ch5.plotting.error_vs_iteration_plotter import (
    plot_error_vs_iteration,
    plot_mc_vs_td_error,
)
from src.chapters.ch5.plotting.heat_map_dice import get_value_grid, plot_dice_values
from src.chapters.ch5.plotting.heat_map_walk import get_value_row, plot_walk_values
from src.core.gadget.math.moving_average import MovingAverage

# ---------------------------------------------------------------------------
# Walk heat map (single row, x=1..5)
# ---------------------------------------------------------------------------


@pytest.fixture
def walk_parameters():
    return produce_walk_parameters()


@pytest.fixture
def walk_memory():
    m = MemoryWalk.create()
    m.write(StateWalk.of(2), -0.51234)
    m.write(StateWalk.of(3), 0.0)
    m.write(StateWalk.of(4), 0.49876)
    return m


def test_value_row_has_one_entry_per_walk_position(walk_parameters, walk_memory):
    row = get_value_row(walk_memory, walk_parameters)
    assert len(row) == 5  # x = 1..5


def test_fail_and_terminal_positions_are_dots(walk_parameters, walk_memory):
    row = get_value_row(walk_memory, walk_parameters)
    assert row[0] == "."  # x=1 (fail), never written by MC
    assert row[4] == "."  # x=5 (terminal), never written by MC


def test_written_positions_show_rounded_values(walk_parameters, walk_memory):
    row = get_value_row(walk_memory, walk_parameters)
    assert row[1] == "-0.51"  # x=2
    assert row[2] == "0.00"   # x=3
    assert row[3] == "0.50"   # x=4


def test_walk_plot_creates_one_text_annotation_per_position(walk_parameters, walk_memory):
    ax = plot_walk_values(walk_memory, walk_parameters)
    assert len(ax.texts) == 5


def test_walk_plot_text_matches_value_row_data(walk_parameters, walk_memory):
    row = get_value_row(walk_memory, walk_parameters)
    ax = plot_walk_values(walk_memory, walk_parameters)
    plotted_texts = {t.get_text() for t in ax.texts}
    assert plotted_texts == set(row)


def test_walk_plot_renders_to_a_buffer_without_raising(walk_parameters, walk_memory):
    ax = plot_walk_values(walk_memory, walk_parameters)
    buf = io.BytesIO()
    ax.figure.savefig(buf, format="png")
    assert buf.tell() > 0


# ---------------------------------------------------------------------------
# Dice heat map (count x sum grid, per action)
# ---------------------------------------------------------------------------


@pytest.fixture
def dice_memory():
    m = StateActionMemoryDice.create()
    m.write(StateDice.of(0, 0), ActionDice.T, 4.5)
    m.write(StateDice.of(3, 1), ActionDice.T, 7.2)
    return m


def test_dice_grid_has_2_rows_and_7_cols(dice_memory):
    grid = get_value_grid(dice_memory, ActionDice.T)
    assert len(grid) == 2       # count in {0,1}
    assert all(len(row) == 7 for row in grid)  # sum in 0..6


def test_dice_grid_invalid_cells_are_dots(dice_memory):
    grid = get_value_grid(dice_memory, ActionDice.T)
    assert grid[1][0] == "."  # (sum=0,count=1) invalid
    assert grid[0][1] == "."  # (sum=1,count=0) invalid


def test_dice_grid_written_valid_cells_show_rounded_values(dice_memory):
    grid = get_value_grid(dice_memory, ActionDice.T)
    assert grid[0][0] == "4.50"  # (sum=0,count=0)
    assert grid[1][3] == "7.20"  # (sum=3,count=1)


def test_dice_grid_unwritten_valid_cells_show_the_optimistic_default(dice_memory):
    """(sum=2,count=1) is a valid cell that was never written -- must
    show the deterministic 4.0 default (NormalSampler(4.0, 0.0)), not a
    dot and not zero."""
    grid = get_value_grid(dice_memory, ActionDice.T)
    assert grid[1][2] == "4.00"


def test_dice_plot_renders_to_a_buffer_without_raising(dice_memory):
    ax = plot_dice_values(dice_memory, ActionDice.T)
    buf = io.BytesIO()
    ax.figure.savefig(buf, format="png")
    assert buf.tell() > 0


def test_dice_plot_for_stop_action_is_independent_of_throw_action(dice_memory):
    dice_memory.write(StateDice.of(0, 0), ActionDice.S, 1.0)
    grid_t = get_value_grid(dice_memory, ActionDice.T)
    grid_s = get_value_grid(dice_memory, ActionDice.S)
    assert grid_t[0][0] == "4.50"
    assert grid_s[0][0] == "1.00"


# ---------------------------------------------------------------------------
# Error-vs-iteration line charts
# ---------------------------------------------------------------------------

ERROR_LIST = [5.0, 4.0, 3.0, 2.0, 1.0, 0.5]
WINDOW = 2


def test_single_series_plot_has_exactly_one_line():
    ax = plot_error_vs_iteration(ERROR_LIST, window_length=WINDOW)
    assert len(ax.lines) == 1


def test_single_series_x_data_is_the_index_range():
    ax = plot_error_vs_iteration(ERROR_LIST, window_length=WINDOW)
    assert list(ax.lines[0].get_xdata()) == pytest.approx(list(range(len(ERROR_LIST))))


def test_single_series_y_data_matches_moving_average_of_the_supplied_error_list():
    ax = plot_error_vs_iteration(ERROR_LIST, window_length=WINDOW)
    expected = MovingAverage(WINDOW, ERROR_LIST).get_filtered()
    assert list(ax.lines[0].get_ydata()) == pytest.approx(expected)


def test_single_series_axis_labels():
    """Java's dice-error runner (RunnerPolicyEvaluationDice) labels this
    chart's x-axis "Fit", while the MC-vs-TD comparison chart
    (RunnerPlotErrorVersusIterationForSplittingPath) labels its x-axis
    "Iteration" -- these are genuinely different Java label strings for
    the same underlying quantity (fit/iteration index), not a typo to
    unify; ``plot_error_vs_iteration`` mirrors the dice runner's usage,
    so its default x-label must be "Fit"."""
    ax = plot_error_vs_iteration(ERROR_LIST, window_length=WINDOW)
    assert ax.get_xlabel() == "Fit"
    assert ax.get_ylabel() == "Error"


def test_mc_vs_td_plot_has_two_lines():
    mc = [5.0, 4.0, 3.0, 2.0]
    td = [4.0, 3.5, 3.0, 2.5]
    ax = plot_mc_vs_td_error(mc, td, window_length=2)
    assert len(ax.lines) == 2


def test_mc_vs_td_legend_labels_match_java_exactly():
    mc = [5.0, 4.0, 3.0, 2.0]
    td = [4.0, 3.5, 3.0, 2.5]
    ax = plot_mc_vs_td_error(mc, td, window_length=2)
    legend = ax.get_legend()
    assert legend is not None
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels == ["Monte carlo", "Policy evaluation"]


def test_mc_vs_td_y_data_matches_each_series_independently_smoothed():
    mc = [5.0, 4.0, 3.0, 2.0]
    td = [4.0, 3.5, 3.0, 2.5]
    ax = plot_mc_vs_td_error(mc, td, window_length=2)
    expected_mc = MovingAverage(2, mc).get_filtered()
    expected_td = MovingAverage(2, td).get_filtered()
    ydata = [list(line.get_ydata()) for line in ax.lines]
    assert expected_mc in ydata
    assert expected_td in ydata


def test_mc_vs_td_plot_renders_to_a_buffer_without_raising():
    mc = [5.0, 4.0, 3.0, 2.0]
    td = [4.0, 3.5, 3.0, 2.5]
    ax = plot_mc_vs_td_error(mc, td, window_length=2)
    buf = io.BytesIO()
    ax.figure.savefig(buf, format="png")
    assert buf.tell() > 0


def test_mc_vs_td_axis_labels():
    mc = [5.0, 4.0, 3.0, 2.0]
    td = [4.0, 3.5, 3.0, 2.5]
    ax = plot_mc_vs_td_error(mc, td, window_length=2)
    assert ax.get_xlabel() == "Iteration"
    assert ax.get_ylabel() == "Error"
